"""Selección del filtro de /run/inference sin GPU ni JVM."""
from __future__ import annotations

import importlib.util
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "api"))

import test_predictor  # noqa: E402,F401
from predictor.base import PredictorMetadata  # noqa: E402
from predictor.featurizer import FEATURE_SPEC_VERSION  # noqa: E402
from predictor.store import clear_cache, save_predictor  # noqa: E402

_spec = importlib.util.spec_from_file_location("inference_filter_mod", ROOT / "pipeline" / "4_run_inference.py")
inf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(inf)


class _RankPredictor(test_predictor._FakePredictor):
    def predict(self, features):
        n = features.X.shape[0]
        values = np.linspace(0.0, 1.0, n)
        return {"ptm": values, "i_ptm": values}


def test_select_top_frac_threshold_none_and_keep_min():
    scores = np.linspace(0.0, 1.0, 10)
    top = inf.select_indices(scores, "top_frac", 0.20, None, None)
    assert int(top.sum()) == 2
    assert top[-1] and top[-2] and not top[0]
    bumped = inf.select_indices(scores, "top_frac", 0.10, 4, None)
    assert int(bumped.sum()) == 4
    threshold = inf.select_indices(scores, "threshold", None, None, 0.5)
    assert int(threshold.sum()) == 5
    forced = inf.select_indices(scores, "threshold", None, 8, 0.95)
    assert int(forced.sum()) == 8
    assert inf.select_indices(scores, "none", None, None, None).all()


def test_feature_spec_mismatch_and_length_are_errors():
    predictor = _RankPredictor()
    seqs = ["TT/AAAA", "TT/CCCC"]
    mpnn = np.array([1.0, 2.0])
    temp = np.array([0.1, 0.1])
    with pytest.raises(ValueError, match="feature_spec_version"):
        inf.apply_predictor_filter(seqs, mpnn, temp, predictor, 4, "v0", "top_frac", 0.5, None, None)
    with pytest.raises(ValueError, match="longitud"):
        inf.apply_predictor_filter(
            ["TT/AAAA", "TT/CC"],
            mpnn,
            temp,
            predictor,
            4,
            FEATURE_SPEC_VERSION,
            "top_frac",
            0.5,
            None,
            None,
        )


def test_filter_runs_alphafold_only_on_selected(tmp_path, monkeypatch):
    import api as api_mod

    monkeypatch.setenv("PREDICTOR_DIR", str(tmp_path / "predictors"))
    clear_cache()
    monkeypatch.setattr(api_mod, "OUTPUTS", tmp_path)
    monkeypatch.setattr(api_mod, "RUN_STATUS_DB", tmp_path / "run_status.db")
    api_mod.init_run_status_db()
    predictor = _RankPredictor()
    predictor._targets = ["ptm", "i_ptm"]
    save_predictor(
        predictor,
        PredictorMetadata(
            predictor_id="pred_filter",
            kind="fake_test",
            created_at="now",
            seq_len=4,
            targets=["ptm", "i_ptm"],
            feature_spec_version=FEATURE_SPEC_VERSION,
            training_rows=4,
            training_unique=4,
            temperatures=[0.1],
            metrics={},
            selected_model="{}",
            accepted=True,
            min_rec_at_10=0.6,
            library_versions={},
        ),
    )
    db = str(tmp_path / "run_status.db")
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO run_status (run_id, task, status, created_at) VALUES ('inf1', 'INFERENCE', 'RUNNING', 'now')"
        )
        conn.execute(
            "INSERT INTO inference_jobs (run_id, status, created_at) VALUES ('inf1', 'RUNNING', 'now')"
        )
        for n, binder in enumerate(["AAAA", "CCCC", "DDDD", "EEEE"]):
            conn.execute(
                "INSERT INTO inference_jobs_records (run_id, n, seq, mpnn, created_at) VALUES (?, ?, ?, ?, ?)",
                ("inf1", n, f"TARGET/{binder}", float(n), "now"),
            )
        conn.commit()

    af_calls = []

    class _Af:
        @staticmethod
        def run_alphafold_only(**kwargs):
            af_calls.append(kwargs["seq"])
            return {"plddt": 1.0, "ptm": 0.9, "i_ptm": 0.8, "pae": 0.1, "rmsd": 0.2}

    real_load = api_mod._load_script_module

    def _load(path, name):
        if name == "mpnn_af_filter":
            return _Af
        return real_load(path, name)

    monkeypatch.setattr(api_mod, "_load_script_module", _load)
    params = api_mod.InferenceParams(
        run_id="inf1",
        predictor_id="pred_filter",
        filter_mode="top_frac",
        keep_frac=0.5,
        mpnn_sampling_temp=0.1,
    )
    api_mod._filter_inference_with_predictor("inf1", params, _Log(), None)
    assert len(af_calls) == 2
    with sqlite3.connect(db) as conn:
        conn.row_factory = sqlite3.Row
        selected = conn.execute("SELECT COUNT(*) FROM inference_jobs_records WHERE selected = 1").fetchone()[0]
        empty_af = conn.execute(
            "SELECT COUNT(*) FROM inference_jobs_records WHERE selected = 0 AND ptm IS NULL"
        ).fetchone()[0]
        job = conn.execute(
            "SELECT candidates_total, candidates_selected, alphafold_runs, status FROM inference_jobs"
        ).fetchone()
    assert selected == 2
    assert empty_af == 2
    assert job["candidates_total"] == 4
    assert job["candidates_selected"] == 2
    assert job["alphafold_runs"] == 2
    assert job["status"] == "COMPLETED"


def test_validation_holdout_is_deterministic_and_skips_already_selected():
    rows = [{"selected": 1 if index < 2 else 0} for index in range(10)]
    marked = inf.apply_validation_holdout(rows, 0.2, "run-a")
    again = [{"selected": 1 if index < 2 else 0} for index in range(10)]
    inf.apply_validation_holdout(again, 0.2, "run-a")
    assert marked == 2
    assert [row["is_validation"] for row in rows] == [row["is_validation"] for row in again]
    assert sum(row["selected"] for row in rows) == 4
    assert all(row["is_validation"] == 0 or row["selected"] == 1 for row in rows)
    assert all(index >= 2 for index, row in enumerate(rows) if row["is_validation"])
    none = [{"selected": 0}]
    assert inf.apply_validation_holdout(none, 0, "run-a") == 0
    assert none[0]["is_validation"] == 0


def test_sample_only_writes_sequences_without_alphafold(tmp_path):
    import test_mpnn_unique as unique

    sequences = [unique._seq(letter * 14) for letter in "CDEF"]
    af_model = unique._Af()
    factory = unique._Factory(sequences)
    stats = unique.run_unique_design(
        loc=str(tmp_path),
        af_model=af_model,
        mk_mpnn_model=factory,
        num_seqs=3,
        max_attempts=10,
        temperature=0.4,
        base_seed=527,
        num_recycles=1,
        af_terms=unique.AF_TERMS,
        known_keys=set(),
        sample_only=True,
    )
    assert stats["sample_only"] is True
    assert stats["accepted"] == 3
    assert stats["skipped_db_duplicates"] == 0
    assert af_model.predicted == []
    assert not (tmp_path / "best.pdb").exists()
    rows = unique._csv_rows(tmp_path)
    assert [row["seq"].split("/")[-1] for row in rows] == ["C" * 14, "D" * 14, "E" * 14]
    assert "ptm" not in rows[0]


class _Log:
    def info(self, *args, **kwargs):
        return None

    def exception(self, *args, **kwargs):
        return None
