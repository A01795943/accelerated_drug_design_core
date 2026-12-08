"""Driver FLAML (kind = flaml_automl), misma interfaz que H2O y sin JVM.

Importa flaml al cargarse. Si no está instalado, el paquete predictor lo omite.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import ClassVar

import joblib
import numpy as np
from flaml import AutoML

from predictor.base import PredictorMetadata, SequencePredictor
from predictor.featurizer import FEATURE_SPEC_VERSION, FeatureBundle
from predictor.registry import register


@register
class FlamlAutoMLPredictor(SequencePredictor):
    """Un AutoML de FLAML por target, task de regresión, métrica r2."""

    kind: ClassVar[str] = "flaml_automl"

    def __init__(self) -> None:
        self._models: dict[str, AutoML] = {}
        self._targets: list[str] = []
        self._seq_len = 0
        self._predictor_id = ""
        self._created_at = ""
        self._leaderboard: list[dict] = []
        self._importance: dict[str, list[dict]] = {}

    def fit(self, features: FeatureBundle, labels: dict[str, np.ndarray], config: dict) -> None:
        self._targets = list(labels.keys())
        self._seq_len = features.seq_len
        self._created_at = datetime.now(timezone.utc).isoformat()
        frame = features.as_dataframe()
        time_budget = int(config.get("time_budget", config.get("max_runtime_secs", 600)))
        estimator_list = config.get("estimator_list", ["lgbm", "xgboost", "rf", "extra_tree"])
        seed = int(config.get("seed", 42))
        for target, values in labels.items():
            automl = AutoML()
            automl.fit(
                dataframe=frame,
                y=np.asarray(values, dtype=np.float64),
                task="regression",
                metric="r2",
                time_budget=time_budget,
                estimator_list=list(estimator_list),
                seed=seed,
            )
            self._models[target] = automl
            self._remember_flaml(target, automl, list(frame.columns))

    def _remember_flaml(self, target: str, automl: AutoML, columns: list[str]) -> None:
        losses = getattr(automl, "best_loss_per_estimator", None) or {}
        for name, loss in losses.items():
            try:
                metric = float(loss)
            except (TypeError, ValueError):
                metric = None
            self._leaderboard.append({
                "target": target,
                "model": str(name),
                "cv_metric": metric,
                "train_time_ms": None,
            })
        estimator = getattr(automl, "best_estimator", None)
        model = getattr(automl, "model", None)
        if estimator is None and model is not None:
            estimator = getattr(model, "estimator", None)
        importances = getattr(estimator, "feature_importances_", None)
        if importances is None:
            return
        pairs = sorted(
            (
                {"feature": columns[i] if i < len(columns) else str(i), "importance": float(value)}
                for i, value in enumerate(np.asarray(importances).tolist())
            ),
            key=lambda item: item["importance"],
            reverse=True,
        )
        self._importance[target] = pairs

    def diagnostics(self) -> dict:
        return {"leaderboard": list(self._leaderboard), "importance": dict(self._importance)}

    def predict(self, features: FeatureBundle) -> dict[str, np.ndarray]:
        frame = features.as_dataframe()
        return {
            target: np.asarray(model.predict(frame), dtype=np.float64)
            for target, model in self._models.items()
        }

    def save(self, dir_path: str) -> None:
        models_dir = os.path.join(dir_path, "models")
        os.makedirs(models_dir, exist_ok=True)
        for target, model in self._models.items():
            joblib.dump(model, os.path.join(models_dir, f"{target}.joblib"))

    @classmethod
    def load(cls, dir_path: str) -> "FlamlAutoMLPredictor":
        models_dir = os.path.join(dir_path, "models")
        predictor = cls()
        for filename in sorted(os.listdir(models_dir)):
            if not filename.endswith(".joblib"):
                continue
            target = filename[: -len(".joblib")]
            predictor._models[target] = joblib.load(os.path.join(models_dir, filename))
        predictor._targets = list(predictor._models.keys())
        manifest_path = os.path.join(dir_path, "manifest.json")
        if os.path.isfile(manifest_path):
            with open(manifest_path, encoding="utf-8") as handle:
                manifest = json.load(handle)
            predictor._seq_len = int(manifest.get("seq_len") or 0)
            predictor._predictor_id = str(manifest.get("predictor_id") or "")
            predictor._created_at = str(manifest.get("created_at") or "")
        return predictor

    def metadata(self) -> PredictorMetadata:
        leaders = {}
        for target, model in self._models.items():
            estimator = getattr(model, "best_estimator", None)
            leaders[target] = type(estimator).__name__ if estimator is not None else ""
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
            library_versions={"flaml": getattr(AutoML, "__module__", "flaml")},
        )
