"""Pruebas del paquete predictor sin GPU, JVM ni red."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from predictor.base import PredictorMetadata, SequencePredictor  # noqa: E402
from predictor.featurizer import (  # noqa: E402
    AA,
    FEATURE_SPEC_VERSION,
    build_features,
    build_features_for_inference,
    dedup_by_binder,
    split_binder,
)
from predictor.metrics import p_at_k, rec_at_b, selection_score  # noqa: E402
from predictor.registry import available_kinds, get_predictor_class, register  # noqa: E402


@register
class _FakePredictor(SequencePredictor):
    kind: ClassVar[str] = "fake_test"

    def __init__(self) -> None:
        self.seen_rows = 0
        self._targets: list[str] = []

    def fit(self, features, labels, config) -> None:
        self.seen_rows = int(features.X.shape[0])
        self._targets = list(labels.keys())

    def predict(self, features):
        n = features.X.shape[0]
        return {name: np.linspace(0.0, 1.0, n) for name in (self._targets or ["ptm"])}

    def save(self, dir_path: str) -> None:
        Path(dir_path, "fake.txt").write_text("ok", encoding="utf-8")

    @classmethod
    def load(cls, dir_path: str) -> "_FakePredictor":
        predictor = cls()
        predictor._targets = ["ptm"]
        return predictor

    def metadata(self) -> PredictorMetadata:
        return PredictorMetadata(
            predictor_id="fake",
            kind=self.kind,
            created_at="",
            seq_len=0,
            targets=self._targets,
            feature_spec_version=FEATURE_SPEC_VERSION,
            training_rows=self.seen_rows,
            training_unique=self.seen_rows,
            temperatures=[],
            metrics={},
            selected_model="{}",
            accepted=False,
            min_rec_at_10=0.6,
            library_versions={},
        )


def test_registry_resolves_fake_and_rejects_unknown():
    assert "fake_test" in available_kinds()
    assert get_predictor_class("fake_test") is _FakePredictor
    with pytest.raises(ValueError, match="fake_missing"):
        get_predictor_class("fake_missing")


def test_score_averages_normalized_ranks():
    predictor = _FakePredictor()
    predictor._targets = ["ptm", "i_ptm"]

    class _Bundle:
        X = np.zeros((4, 1), dtype=np.float32)
        column_names = ["x"]

    # predict devuelve linspace idéntico en ambos targets: el rank-average es el rango de uno.
    scores = predictor.score(_Bundle())
    assert scores.shape == (4,)
    assert scores[0] == pytest.approx(0.0)
    assert scores[-1] == pytest.approx(1.0)
    assert scores[1] < scores[2]


def test_one_hot_matches_notebook_indexing():
    frame = pd.DataFrame({"binder": ["AC"], "mpnn": [1.5], "temperature": [0.2]})
    bundle, excluded = build_features(frame)
    assert excluded == []
    assert bundle.seq_len == 2
    assert bundle.X.shape == (1, 2 * 20 + 2 + 2 * 6)
    assert bundle.X[0, 0] == 1.0  # pos 0, A
    assert bundle.X[0, 1] == 0.0
    assert bundle.X[0, 20 + AA.index("C")] == 1.0
    aux_at = 40
    assert bundle.X[0, aux_at] == pytest.approx(1.5)
    assert bundle.X[0, aux_at + 1] == pytest.approx(0.2)
    assert bundle.column_names[0] == "oh_p0_A"
    assert bundle.column_names[aux_at:aux_at + 2] == ["mpnn", "temperature"]


def test_dedup_averages_duplicate_binders_and_sorts():
    records = [
        {"seq": "TARGET/BBB", "ptm": 0.2, "i_ptm": 0.4, "mpnn": 1.0, "temperature": 0.1},
        {"seq": "TARGET/BBB", "ptm": 0.4, "i_ptm": 0.6, "mpnn": 3.0, "temperature": 0.3},
        {"seq": "TARGET/AAA", "ptm": 0.9, "i_ptm": 0.1, "mpnn": 2.0, "temperature": 0.2},
    ]
    frame = dedup_by_binder(records)
    assert list(frame["binder"]) == ["AAA", "BBB"]
    bbb = frame.loc[frame["binder"] == "BBB"].iloc[0]
    assert bbb["ptm"] == pytest.approx(0.3)
    assert bbb["i_ptm"] == pytest.approx(0.5)
    assert bbb["mpnn"] == pytest.approx(2.0)
    assert bbb["temperature"] == pytest.approx(0.2)


def test_split_binder_requires_slash():
    assert split_binder("AAAA/CCCC") == "CCCC"
    with pytest.raises(ValueError):
        split_binder("CCCC")


def test_fixed_length_assert_and_inference_exclusion():
    frame = pd.DataFrame(
        {"binder": ["AAAA", "AA"], "mpnn": [1.0, 2.0], "temperature": [0.1, 0.2]}
    )
    with pytest.raises(AssertionError, match="longitud fija"):
        build_features(frame)
    bundle, excluded = build_features(frame, seq_len=4)
    assert excluded == [1]
    assert bundle.X.shape[0] == 1
    assert bundle.X[0, 4 * 20] == pytest.approx(1.0)


def test_feature_spec_version_mismatch():
    with pytest.raises(ValueError, match="feature_spec_version"):
        build_features_for_inference(
            ["TT/AAAA"],
            np.array([1.0]),
            np.array([0.1]),
            seq_len=4,
            feature_spec_version="v0",
        )


def test_rec_at_b_hand_cases_and_selection_score():
    truth = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=float)
    perfect = truth.copy()
    reversed_pred = truth[::-1].copy()
    assert rec_at_b(truth, perfect, 0.10, 0.10) == pytest.approx(1.0)
    assert rec_at_b(truth, reversed_pred, 0.10, 0.10) == pytest.approx(0.0)
    # K = round(0.2*10) = 2 mejores reales son índices 9 y 8.
    # Presupuesto 2. Predicción que solo acierta el segundo mejor.
    partial = np.array([0, 0, 0, 0, 0, 0, 0, 9, 0, 1], dtype=float)
    assert rec_at_b(truth, partial, 0.20, 0.20) == pytest.approx(0.5)
    assert p_at_k(truth, perfect, 2) == pytest.approx(1.0)
    score = selection_score(
        {"ptm": truth, "i_ptm": truth},
        {"ptm": perfect, "i_ptm": reversed_pred},
        0.10,
        0.10,
    )
    assert score == pytest.approx(0.5)
