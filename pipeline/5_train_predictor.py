"""Paso 5: entrena un predictor por backbone y lo guarda en el store del core.

Lee los records desde un JSON (no por argv). Actualiza predictor_jobs, predictor_job_cv
y run_status (task PREDICTOR_TRAIN). Un predictor rechazado por la métrica se guarda
igual y el job queda COMPLETED: quien decide no filtrar es el backend.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.logger import get_logger, resolve_run_id  # noqa: E402
from predictor.base import PredictorMetadata  # noqa: E402
from predictor.featurizer import FEATURE_SPEC_VERSION, FeatureBundle, build_features, dedup_by_binder  # noqa: E402
from predictor.metrics import mae, r2, rec_at_b, spearman, target_report  # noqa: E402
from predictor.registry import get_predictor_class  # noqa: E402
from predictor.store import save_predictor  # noqa: E402

PROCESS_NAME = "5_train_predictor.py"
TASK = "PREDICTOR_TRAIN"
STATUS_COMPLETED = "COMPLETED"
STATUS_ERROR = "ERROR"
MIN_UNIQUE = 50


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _finish(db_path: str, run_id: str, status: str, error: str | None, fields: dict | None = None) -> None:
    """Cierra predictor_jobs y run_status. run_status no tiene completed_at; usa updated_at."""
    now = _now()
    fields = fields or {}
    assignments = ["status = ?", "error = ?", "completed_at = ?"]
    values: list = [status, error, now]
    for key, value in fields.items():
        assignments.append(f"{key} = ?")
        values.append(value)
    values.append(run_id)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            f"UPDATE predictor_jobs SET {', '.join(assignments)} WHERE run_id = ?",
            values,
        )
        conn.execute(
            "UPDATE run_status SET status = ?, error_details = ?, updated_at = ? WHERE run_id = ? AND task = ?",
            (status, error, now, run_id, TASK),
        )
        conn.commit()


def _insert_cv(db_path: str, run_id: str, fold: int, target: str, model_id: str, scores: dict) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictor_job_cv (run_id, fold, target, model_id, r2, mae, spearman, rec_at_b)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (run_id, fold, target, model_id, scores["r2"], scores["mae"], scores["spearman"], scores["rec_at_b"]),
        )
        conn.commit()


def _slice_bundle(bundle: FeatureBundle, indices: np.ndarray) -> FeatureBundle:
    return FeatureBundle(
        X=bundle.X[indices],
        seq_len=bundle.seq_len,
        feature_spec_version=bundle.feature_spec_version,
        column_names=bundle.column_names,
    )


def _slice_labels(labels: dict[str, np.ndarray], indices: np.ndarray) -> dict[str, np.ndarray]:
    return {name: values[indices] for name, values in labels.items()}


def iter_group_folds(binders: np.ndarray, n_splits: int, seed: int):
    """GroupKFold por secuencia. Una secuencia duplicada no puede caer en train y test."""
    from sklearn.model_selection import GroupKFold

    binders = np.asarray(binders)
    order = np.random.RandomState(seed).permutation(len(binders))
    groups = binders[order]
    splitter = GroupKFold(n_splits=n_splits)
    for train_rel, test_rel in splitter.split(np.zeros(len(order)), groups=groups):
        yield order[train_rel], order[test_rel]


def _learning_curve(cls, bundle: FeatureBundle, labels: dict[str, np.ndarray], binders: np.ndarray, target: str, automl: dict, seed: int) -> list[dict]:
    """Spearman y r2 en un test fijo, entrenando con el 25/50/75/100% del resto."""
    if len(binders) < 5:
        return []
    train_idx, test_idx = next(iter_group_folds(binders, 5, seed))
    order = np.random.RandomState(seed).permutation(train_idx)
    curve = []
    for fraction in (0.25, 0.50, 0.75, 1.0):
        take = max(1, int(round(len(order) * fraction)))
        chosen = order[:take]
        model = cls()
        model.fit(_slice_bundle(bundle, chosen), _slice_labels(labels, chosen), automl)
        pred = model.predict(_slice_bundle(bundle, test_idx))[target]
        curve.append({
            "fraction": fraction,
            "target": target,
            "n_train": int(take),
            "spearman": spearman(labels[target][test_idx], pred),
            "r2": r2(labels[target][test_idx], pred),
        })
    return curve


def _library_versions() -> dict:
    versions = {"numpy": np.__version__}
    try:
        import pandas

        versions["pandas"] = pandas.__version__
    except Exception:
        pass
    try:
        import sklearn

        versions["scikit-learn"] = sklearn.__version__
    except Exception:
        pass
    return versions


def run_training(params: dict, db_path: str, run_logger) -> None:
    """Ejecuta dedup, CV, modelo final y persistencia. Marca ERROR o COMPLETED."""
    run_id = params["run_id"]
    kind = params.get("kind") or "h2o_automl"
    targets = list(params.get("targets") or ["ptm", "i_ptm"])
    top_frac = float(params.get("top_frac", 0.10))
    budget_frac = float(params.get("budget_frac", 0.10))
    min_rec = float(params.get("min_rec_at_10", 0.6))
    acceptance_target = str(params.get("acceptance_target") or "i_ptm")
    learning_curve = bool(params.get("learning_curve", True))
    cv_folds = int(params.get("cv_folds", 5))
    seed = int(params.get("seed", 42))
    automl = dict(params.get("automl") or {})
    automl.setdefault("seed", seed)
    records = list(params.get("records") or [])
    training_rows = len(records)

    if kind == "h2o_automl":
        try:
            from predictor.drivers.h2o_automl import _ensure_cluster

            _ensure_cluster(automl)
        except Exception as exc:
            message = f"falta la JVM en el contenedor: H2O no pudo arrancar ({exc})"
            run_logger.error(message)
            run_logger.error(traceback.format_exc())
            _finish(db_path, run_id, STATUS_ERROR, message)
            return

    try:
        frame = dedup_by_binder(records)
    except ValueError as exc:
        _finish(db_path, run_id, STATUS_ERROR, str(exc))
        return
    training_unique = int(len(frame))
    run_logger.info("training_rows=%d training_unique=%d", training_rows, training_unique)
    if training_unique < MIN_UNIQUE:
        _finish(
            db_path,
            run_id,
            STATUS_ERROR,
            f"secuencias únicas insuficientes: {training_unique} < {MIN_UNIQUE} (filas originales {training_rows})",
        )
        return

    try:
        bundle, _excluded = build_features(frame)
    except AssertionError as exc:
        _finish(db_path, run_id, STATUS_ERROR, str(exc))
        return

    labels = {name: frame[name].to_numpy(dtype=np.float64) for name in targets}
    if acceptance_target not in labels:
        _finish(db_path, run_id, STATUS_ERROR, f"el target de aceptación '{acceptance_target}' no está en el entrenamiento")
        return
    if any(np.isnan(values).any() for values in labels.values()):
        _finish(db_path, run_id, STATUS_ERROR, "hay etiquetas nulas en ptm o i_ptm tras el dedup")
        return

    if training_unique < cv_folds:
        _finish(db_path, run_id, STATUS_ERROR, f"cv_folds={cv_folds} es mayor que las secuencias únicas ({training_unique})")
        return

    fold_scores: list[float] = []
    per_target: dict[str, dict[str, list[float]]] = {name: {"r2": [], "mae": [], "spearman": [], "rec_at_b": []} for name in targets}
    oof = {name: np.full(training_unique, np.nan) for name in targets}
    started = time.time()
    binders = frame["binder"].to_numpy()
    try:
        cls = get_predictor_class(kind)
    except ValueError as exc:
        _finish(db_path, run_id, STATUS_ERROR, str(exc))
        return

    for fold, (train_idx, test_idx) in enumerate(iter_group_folds(binders, cv_folds, seed)):
        fold_started = time.time()
        model = cls()
        model.fit(_slice_bundle(bundle, train_idx), _slice_labels(labels, train_idx), automl)
        preds = model.predict(_slice_bundle(bundle, test_idx))
        model_id = model.metadata().selected_model
        truth = _slice_labels(labels, test_idx)
        fold_score = rec_at_b(truth[acceptance_target], preds[acceptance_target], top_frac, budget_frac)
        fold_scores.append(fold_score)
        for target in targets:
            oof[target][test_idx] = preds[target]
            scores = {
                "r2": r2(truth[target], preds[target]),
                "mae": mae(truth[target], preds[target]),
                "spearman": spearman(truth[target], preds[target]),
                "rec_at_b": rec_at_b(truth[target], preds[target], top_frac, budget_frac),
            }
            for key, value in scores.items():
                per_target[target][key].append(value)
            _insert_cv(db_path, run_id, fold, target, model_id, scores)
        elapsed = time.time() - started
        done = fold + 1
        eta = (elapsed / done) * (cv_folds - done)
        run_logger.info(
            "fold %d/%d selection_score=%.4f elapsed=%.1fs ETA=%.0fs fold_sec=%.1f",
            done,
            cv_folds,
            fold_score,
            elapsed,
            eta,
            time.time() - fold_started,
        )

    score = float(rec_at_b(labels[acceptance_target], oof[acceptance_target], top_frac, budget_frac))
    accepted = score >= min_rec
    metrics = {
        target: target_report(labels[target], oof[target], top_frac, budget_frac, seed)
        for target in targets
    }
    for target, bucket in per_target.items():
        metrics[target]["fold_mean"] = {
            key: float(np.mean(values)) if values else None
            for key, values in bucket.items()
        }
    metrics["selection_score"] = score
    metrics["acceptance_target"] = acceptance_target
    metrics["metrics_available"] = True
    metrics["training_unique"] = training_unique
    temperatures = sorted({float(value) for value in frame["temperature"].dropna().tolist()})

    final = cls()
    final.fit(bundle, labels, automl)
    diagnostics = final.diagnostics() if hasattr(final, "diagnostics") else {}
    metrics["leaderboard"] = list(diagnostics.get("leaderboard") or [])
    metrics["importance"] = dict(diagnostics.get("importance") or {})
    metrics["learning_curve"] = (
        _learning_curve(cls, bundle, labels, binders, acceptance_target, automl, seed)
        if learning_curve
        else []
    )
    selected = final.metadata().selected_model
    meta = PredictorMetadata(
        predictor_id=params["predictor_id"],
        kind=kind,
        created_at=_now(),
        seq_len=bundle.seq_len,
        targets=targets,
        feature_spec_version=FEATURE_SPEC_VERSION,
        training_rows=training_rows,
        training_unique=training_unique,
        temperatures=temperatures,
        metrics=metrics,
        selected_model=selected,
        accepted=accepted,
        min_rec_at_10=min_rec,
        library_versions=_library_versions(),
    )
    directory = save_predictor(final, meta)
    oof_payload = {
        "seed": seed,
        "seq_id": frame["binder"].astype(str).tolist(),
        "targets": {
            name: {
                "y_true": labels[name].tolist(),
                "y_pred": [None if np.isnan(value) else float(value) for value in oof[name]],
                "metrics": metrics[name],
            }
            for name in targets
        },
    }
    Path(directory, "oof.json").write_text(json.dumps(oof_payload), encoding="utf-8")
    if kind == "h2o_automl":
        try:
            from predictor.drivers.h2o_automl import shutdown_cluster_if_started

            shutdown_cluster_if_started()
        except Exception as exc:
            run_logger.warning("no se apagó el cluster H2O: %s", exc)

    run_logger.info("COMPLETED selection_score=%.4f accepted=%s", score, accepted)
    _finish(
        db_path,
        run_id,
        STATUS_COMPLETED,
        None,
        {
            "seq_len": bundle.seq_len,
            "training_rows": training_rows,
            "training_unique": training_unique,
            "temperatures": json.dumps(temperatures),
            "selection_score": score,
            "accepted": 1 if accepted else 0,
            "metrics_json": json.dumps(metrics),
            "selected_model": selected,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5: train a backbone sequence predictor")
    parser.add_argument("--run_id", "--run-id", dest="run_id", type=str, default=None)
    parser.add_argument("--run_status_db", type=str, required=True)
    parser.add_argument("--params_json", type=str, required=True)
    args = parser.parse_args()
    params = json.loads(Path(args.params_json).read_text(encoding="utf-8"))
    run_id = resolve_run_id(args.run_id or params.get("run_id"))
    params["run_id"] = run_id
    run_logger = get_logger(run_id, PROCESS_NAME)
    run_logger.info("%s started", PROCESS_NAME)
    try:
        run_training(params, args.run_status_db, run_logger)
    except Exception as exc:
        run_logger.exception("entrenamiento falló: %s", exc)
        _finish(args.run_status_db, run_id, STATUS_ERROR, str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
