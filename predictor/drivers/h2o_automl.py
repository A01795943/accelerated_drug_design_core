"""Driver H2O AutoML (kind = h2o_automl).

Requiere una JVM en el contenedor tanto para entrenar como para predecir
(cargar un modelo guardado también llama a h2o.init). Ver el cambio de
Dockerfile del Prompt 7: openjdk-17-jre-headless. Este módulo importa h2o
al cargarse; si no está instalado, el paquete predictor lo omite.
"""
from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from typing import ClassVar

import h2o
import numpy as np
from h2o.automl import H2OAutoML

from predictor.base import PredictorMetadata, SequencePredictor
from predictor.featurizer import FEATURE_SPEC_VERSION, FeatureBundle
from predictor.registry import register

logger = logging.getLogger(__name__)

_CLUSTER_STARTED_HERE = False
_DEFAULT_IP = "127.0.0.1"
_DEFAULT_PORT = 54321


def _ensure_cluster(config: dict | None = None) -> None:
    """Arranca H2O una sola vez. Idempotente entre fit y load."""
    global _CLUSTER_STARTED_HERE
    config = config or {}
    try:
        cluster = h2o.cluster()
    except Exception:
        cluster = None
    if cluster is not None:
        try:
            if cluster.is_running():
                return
        except Exception:
            pass
    nthreads = int(config.get("nthreads", os.environ.get("H2O_NTHREADS", -1)))
    max_mem = str(config.get("max_mem_size", os.environ.get("H2O_MAX_MEM", "4g")))
    h2o.init(
        ip=_DEFAULT_IP,
        port=int(config.get("port", _DEFAULT_PORT)),
        nthreads=nthreads,
        max_mem_size=max_mem,
        strict_version_check=False,
    )
    _CLUSTER_STARTED_HERE = True


def shutdown_cluster_if_started() -> None:
    """Apaga el cluster solo si este proceso lo arrancó. load() no lo llama."""
    global _CLUSTER_STARTED_HERE
    if not _CLUSTER_STARTED_HERE:
        return
    try:
        h2o.cluster().shutdown()
    except Exception as exc:
        logger.warning("no se pudo apagar el cluster H2O: %s", exc)
    _CLUSTER_STARTED_HERE = False


@register
class H2OAutoMLPredictor(SequencePredictor):
    """Un AutoML de H2O por target, sobre columnas con nombre estable."""

    kind: ClassVar[str] = "h2o_automl"

    def __init__(self) -> None:
        self._models: dict[str, object] = {}
        self._model_files: dict[str, str] = {}
        self._targets: list[str] = []
        self._seq_len = 0
        self._config: dict = {}
        self._predictor_id = ""
        self._created_at = ""
        self._leaderboard: list[dict] = []
        self._importance: dict[str, list[dict]] = {}

    def fit(self, features: FeatureBundle, labels: dict[str, np.ndarray], config: dict) -> None:
        _ensure_cluster(config)
        self._config = dict(config)
        self._targets = list(labels.keys())
        self._seq_len = features.seq_len
        self._created_at = datetime.now(timezone.utc).isoformat()
        frame = features.as_dataframe()
        max_runtime = int(config.get("max_runtime_secs", 600))
        max_models = int(config.get("max_models", 20))
        sort_metric = str(config.get("sort_metric", "RMSE"))
        exclude = config.get("exclude_algos")
        nfolds = int(config.get("nfolds", 0))
        seed = int(config.get("seed", 42))
        for target, values in labels.items():
            work = frame.copy()
            work[target] = np.asarray(values, dtype=np.float64)
            hf = h2o.H2OFrame(work)
            automl = H2OAutoML(
                max_runtime_secs=max_runtime,
                max_models=max_models,
                sort_metric=sort_metric,
                exclude_algos=exclude,
                nfolds=nfolds,
                seed=seed,
                verbosity=None,
            )
            automl.train(y=target, training_frame=hf)
            self._models[target] = automl.leader
            self._remember_h2o(target, automl, sort_metric)

    def _remember_h2o(self, target: str, automl: H2OAutoML, sort_metric: str) -> None:
        metric_col = sort_metric.lower()
        try:
            board = automl.leaderboard.as_data_frame()
            for _, row in board.iterrows():
                value = row[metric_col] if metric_col in board.columns else None
                self._leaderboard.append({
                    "target": target,
                    "model": str(row["model_id"]),
                    "cv_metric": None if value is None else float(value),
                    "train_time_ms": None,
                })
        except Exception as exc:
            logger.warning("no se pudo leer el leaderboard de %s: %s", target, exc)
        try:
            table = automl.leader.varimp(use_pandas=True)
            if table is None:
                return
            ranked = []
            for _, row in table.iterrows():
                ranked.append({
                    "feature": str(row.iloc[0]),
                    "importance": float(row.iloc[1]),
                })
            self._importance[target] = ranked
        except Exception as exc:
            logger.warning("no se pudo leer la importancia de %s: %s", target, exc)

    def diagnostics(self) -> dict:
        return {"leaderboard": list(self._leaderboard), "importance": dict(self._importance)}

    def predict(self, features: FeatureBundle) -> dict[str, np.ndarray]:
        _ensure_cluster(self._config)
        hf = h2o.H2OFrame(features.as_dataframe())
        output: dict[str, np.ndarray] = {}
        for target, model in self._models.items():
            pred = model.predict(hf)
            output[target] = pred.as_data_frame(use_multi_thread=False).iloc[:, 0].to_numpy(dtype=np.float64)
        return output

    def save(self, dir_path: str) -> None:
        models_dir = os.path.join(dir_path, "models")
        mojo_dir = os.path.join(dir_path, "mojo")
        os.makedirs(models_dir, exist_ok=True)
        os.makedirs(mojo_dir, exist_ok=True)
        saved: dict[str, str] = {}
        for target, model in self._models.items():
            target_dir = os.path.join(models_dir, target)
            os.makedirs(target_dir, exist_ok=True)
            path = h2o.save_model(model=model, path=target_dir, force=True)
            saved[target] = os.path.basename(path)
            try:
                model.download_mojo(path=os.path.join(mojo_dir, f"{target}.zip"), genmodel_name=f"{target}.zip")
            except Exception as exc:
                logger.warning("no se pudo exportar el MOJO de %s: %s", target, exc)
        self._model_files = saved
        with open(os.path.join(dir_path, "models_index.json"), "w", encoding="utf-8") as handle:
            json.dump(saved, handle)

    @classmethod
    def load(cls, dir_path: str) -> "H2OAutoMLPredictor":
        _ensure_cluster()
        index_path = os.path.join(dir_path, "models_index.json")
        with open(index_path, encoding="utf-8") as handle:
            saved = json.load(handle)
        predictor = cls()
        predictor._model_files = saved
        for target, filename in saved.items():
            path = os.path.join(dir_path, "models", target, filename)
            predictor._models[target] = h2o.load_model(path)
        predictor._targets = list(saved.keys())
        manifest_path = os.path.join(dir_path, "manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            predictor._seq_len = int(manifest.get("seq_len") or 0)
            predictor._predictor_id = str(manifest.get("predictor_id") or "")
            predictor._created_at = str(manifest.get("created_at") or "")
        return predictor

    def metadata(self) -> PredictorMetadata:
        leaders = {target: getattr(model, "model_id", "") for target, model in self._models.items()}
        return PredictorMetadata(
            predictor_id=self._predictor_id,
            kind=self.kind,
            created_at=self._created_at,
            seq_len=self._seq_len,
            targets=list(self._targets),
            feature_spec_version=FEATURE_SPEC_VERSION,
            training_rows=0,
            training_unique=0,
            temperatures=[],
            metrics={},
            selected_model=json.dumps(leaders),
            accepted=False,
            min_rec_at_10=0.6,
            library_versions={"h2o": getattr(h2o, "__version__", "unknown")},
        )
