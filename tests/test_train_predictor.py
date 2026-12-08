"""Entrena con el driver falso, sin GPU ni JVM."""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pipeline"))

import importlib.util

import test_predictor  # noqa: E402,F401  registra fake_test

_spec = importlib.util.spec_from_file_location(
    "train_predictor_script",
    ROOT / "pipeline" / "5_train_predictor.py",
)
_train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_train)


def _db(tmp_path: Path) -> str:
    path = tmp_path / "run_status.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(
            """
            CREATE TABLE run_status (
                run_id TEXT NOT NULL, task TEXT NOT NULL, status TEXT NOT NULL,
                error_details TEXT, output_pdbs TEXT, output_csv TEXT, output_fasta TEXT,
                created_at TEXT NOT NULL, updated_at TEXT, worker_pid INTEGER,
                PRIMARY KEY (run_id, task)
            );
            CREATE TABLE predictor_jobs (
                run_id TEXT PRIMARY KEY, predictor_id TEXT, status TEXT, task TEXT,
                kind TEXT, targets TEXT, top_frac REAL, budget_frac REAL, min_rec_at_10 REAL,
                cv_folds INTEGER, seed INTEGER, seq_len INTEGER, training_rows INTEGER,
                training_unique INTEGER, temperatures TEXT, selection_score REAL,
                accepted INTEGER, metrics_json TEXT, selected_model TEXT, error TEXT,
                worker_pid INTEGER, created_at TIMESTAMP, completed_at TIMESTAMP
            );
            CREATE TABLE predictor_job_cv (
                id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, fold INTEGER,
                target TEXT, model_id TEXT, r2 REAL, mae REAL, spearman REAL, rec_at_b REAL
            );
            """
        )
        conn.execute(
            "INSERT INTO run_status (run_id, task, status, created_at) VALUES (?, ?, ?, ?)",
            ("run1", "PREDICTOR_TRAIN", "RUNNING", "now"),
        )
        conn.execute(
            "INSERT INTO predictor_jobs (run_id, predictor_id, status, task, created_at) VALUES (?, ?, ?, ?, ?)",
            ("run1", "pred1", "RUNNING", "PREDICTOR_TRAIN", "now"),
        )
        conn.commit()
    return str(path)


def _records(n: int = 60) -> list[dict]:
    rows = []
    for i in range(n):
        binder = f"{'A' if i % 2 == 0 else 'C'}{'D' * 7}"
        # binders únicos: variar el segundo residuo
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        binder = alphabet[i % 20] + alphabet[(i // 20) % 20] + "A" * 6
        rows.append(
            {
                "seq": f"TARGET/{binder}",
                "ptm": (i % 10) / 10,
                "i_ptm": ((i + 3) % 10) / 10,
                "mpnn": float(i),
                "temperature": 0.1 if i % 2 == 0 else 0.3,
            }
        )
    return rows


def test_training_completes_with_fake_driver(tmp_path, monkeypatch):
    pytest.importorskip("sklearn")
    monkeypatch.setenv("PREDICTOR_DIR", str(tmp_path / "predictors"))
    db_path = _db(tmp_path)
    params = {
        "run_id": "run1",
        "predictor_id": "pred1",
        "records": _records(60),
        "targets": ["ptm", "i_ptm"],
        "kind": "fake_test",
        "top_frac": 0.10,
        "budget_frac": 0.10,
        "min_rec_at_10": 0.6,
        "cv_folds": 5,
        "seed": 1,
        "automl": {},
    }
    _train.run_training(params, db_path, _Logger())
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        job = conn.execute("SELECT * FROM predictor_jobs WHERE run_id = 'run1'").fetchone()
        cv = conn.execute("SELECT COUNT(*) FROM predictor_job_cv").fetchone()[0]
        status = conn.execute("SELECT status FROM run_status WHERE run_id = 'run1'").fetchone()[0]
    assert job["status"] == "COMPLETED"
    assert status == "COMPLETED"
    assert job["error"] is None
    assert job["training_rows"] == 60
    assert job["training_unique"] == 60
    assert cv == 10
    assert (tmp_path / "predictors" / "pred1" / "manifest.json").is_file()
    manifest = json.loads((tmp_path / "predictors" / "pred1" / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["accepted"] in (True, False)
    assert "selection_score" in manifest["metrics"]


def test_too_few_unique_sequences_is_error(tmp_path, monkeypatch):
    monkeypatch.setenv("PREDICTOR_DIR", str(tmp_path / "predictors"))
    db_path = _db(tmp_path)
    params = {
        "run_id": "run1",
        "predictor_id": "pred1",
        "records": _records(10),
        "kind": "fake_test",
        "targets": ["ptm", "i_ptm"],
    }
    _train.run_training(params, db_path, _Logger())
    with sqlite3.connect(db_path) as conn:
        status, error = conn.execute("SELECT status, error FROM predictor_jobs").fetchone()
    assert status == "ERROR"
    assert "únicas" in error


class _Logger:
    def info(self, *args, **kwargs):
        return None

    def error(self, *args, **kwargs):
        return None

    def warning(self, *args, **kwargs):
        return None

    def exception(self, *args, **kwargs):
        return None
