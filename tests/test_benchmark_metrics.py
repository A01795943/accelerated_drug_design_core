"""Métricas OOF con respuesta conocida y folds sin fuga de secuencia."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))

from predictor.metrics import target_report  # noqa: E402


def test_perfect_prediction_has_known_metrics():
    truth = np.arange(10, dtype=np.float64)
    report = target_report(truth, truth.copy(), top_frac=0.10, budget_frac=0.10, seed=42, n_boot=200)
    assert report["r2"] == pytest.approx(1.0)
    assert report["mae"] == pytest.approx(0.0)
    assert report["rmse"] == pytest.approx(0.0)
    assert report["spearman"] == pytest.approx(1.0)
    assert report["precision_at_k"] == pytest.approx(1.0)
    assert report["k"] == 1
    assert report["enrichment"] == pytest.approx(10.0)
    assert report["rec_at_10"] == pytest.approx(1.0)
    assert report["r2_ci95"][0] == pytest.approx(1.0)
    assert report["spearman_ci95"][1] == pytest.approx(1.0)


def test_duplicate_binder_never_crosses_a_fold():
    pytest.importorskip("sklearn")
    import importlib.util

    spec = importlib.util.spec_from_file_location("train_predictor_script", ROOT / "pipeline" / "5_train_predictor.py")
    train = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(train)
    binders = np.array(["A", "A", "B", "B", "C", "C", "D", "D", "E", "E"])
    seen = 0
    for train_idx, test_idx in train.iter_group_folds(binders, 5, seed=1):
        seen += 1
        assert set(binders[train_idx]).isdisjoint(set(binders[test_idx]))
        assert len(set(train_idx).intersection(test_idx)) == 0
    assert seen == 5
