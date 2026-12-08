"""
REST API for the drug design pipeline.
Run with: uvicorn api:app --host 0.0.0.0 --port 8000
"""
import ast
import json
import logging
import os
import re
import sqlite3
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import importlib.util

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("drug_design_api")

app = FastAPI(
    title="Drug Design Pipeline API",
    description="Run RFdiffusion, ProteinMPNN, and Rosetta steps individually or as a full pipeline.",
    version="1.0",
)

WORKSPACE = Path("/workspace")
REPO = WORKSPACE / "repo"
PIPELINE = REPO / "pipeline"
OUTPUTS = WORKSPACE / "outputs"
LOGS = WORKSPACE / "logs"

if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from common.logger import (
    get_log_path,
    get_logger,
    list_run_logs,
    log_subprocess_result,
    read_log_content,
    resolve_run_id,
    run_env_for_child,
)
from system_metrics import collect_system_metrics

SCRIPT_RFDIFFUSION = PIPELINE / "1_run_rfdiffusion.py"
SCRIPT_MPNN = PIPELINE / "2_run_mpnn_af.py"
SCRIPT_ROSETTA = PIPELINE / "3_run_rosetta.py"
SCRIPT_INFERENCE_MODEL = PIPELINE / "4_run_inference.py"
SCRIPT_TRAIN_PREDICTOR = PIPELINE / "5_train_predictor.py"

# Run status DB (file-based so child scripts can update it)
RUN_STATUS_DB = OUTPUTS / "run_status.db"
TASK_RD_DIFFUSION = "RD_DIFFUSION"
TASK_MPNN_RF_DIFFUSION = "MPNN+RF_DIFFUSION"
TASK_INFERENCE = "INFERENCE"
TASK_PREDICTOR_TRAIN = "PREDICTOR_TRAIN"
STATUS_RUNNING = "RUNNING"
STATUS_COMPLETED = "COMPLETED"
STATUS_ERROR = "ERROR"
ORPHAN_ERROR = "orphaned: core restarted"

# Default timeout for long-running steps (seconds)
STEP_TIMEOUT = 7200


def get_run_status_db_path() -> Path:
    """Path to run status DB; ensure outputs dir exists."""
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    return RUN_STATUS_DB


def init_run_status_db() -> None:
    """Create run_status table if it does not exist; add related tables if missing."""
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS run_status (
                run_id TEXT NOT NULL,
                task TEXT NOT NULL,
                status TEXT NOT NULL,
                error_details TEXT,
                output_pdbs TEXT,
                output_csv TEXT,
                output_fasta TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT,
                PRIMARY KEY (run_id, task)
            )
        """)
        conn.commit()
        for col, col_type in (
            ("output_csv", "TEXT"),
            ("output_fasta", "TEXT"),
            ("worker_pid", "INTEGER"),
        ):
            try:
                conn.execute(f"ALTER TABLE run_status ADD COLUMN {col} {col_type}")
                conn.commit()
            except sqlite3.OperationalError:
                pass
        # MPNN results tables (summary + detail for completed runs)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS mpnn_run_summary (
                run_id TEXT PRIMARY KEY,
                param_details TEXT,
                fasta_content TEXT,
                best_pdb_content TEXT,
                created_at TEXT NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS mpnn_run_detail (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                n INTEGER NOT NULL,
                design INTEGER,
                mpnn REAL,
                plddt REAL,
                ptm REAL,
                i_ptm REAL,
                pae REAL,
                rmsd REAL,
                seq TEXT,
                pdb_content TEXT,
                created_at TEXT,
                FOREIGN KEY (run_id) REFERENCES mpnn_run_summary(run_id)
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_mpnn_run_detail_run_id ON mpnn_run_detail(run_id)")
        conn.commit()
        try:
            conn.execute("ALTER TABLE mpnn_run_detail ADD COLUMN pdb_content TEXT")
            conn.commit()
        except sqlite3.OperationalError:
            pass
        # Inference jobs and records
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_jobs (
                run_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                error_details TEXT,
                created_at TEXT NOT NULL,
                completed_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS inference_jobs_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL,
                n INTEGER NOT NULL,
                seq TEXT,
                mpnn REAL,
                plddt REAL,
                ptm REAL,
                i_ptm REAL,
                predicted_ptm REAL,
                predicted_i_ptm REAL,
                pae REAL,
                i_pae REAL,
                rmsd REAL,
                status TEXT,
                created_at TEXT,
                updated_at TEXT,
                FOREIGN KEY (run_id) REFERENCES inference_jobs(run_id)
            )
        """)
        # Backward-compatible: add predicted_ptm / predicted_i_ptm if table already existed
        for col in ("predicted_ptm", "predicted_i_ptm"):
            try:
                conn.execute(f"ALTER TABLE inference_jobs_records ADD COLUMN {col} REAL")
                conn.commit()
            except sqlite3.OperationalError:
                pass
        conn.execute("CREATE INDEX IF NOT EXISTS idx_inference_records_run_id ON inference_jobs_records(run_id)")
        _ensure_inference_filter_columns(conn)
        conn.commit()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictor_jobs (
                run_id TEXT PRIMARY KEY,
                predictor_id TEXT,
                status TEXT,
                task TEXT,
                kind TEXT,
                targets TEXT,
                top_frac REAL,
                budget_frac REAL,
                min_rec_at_10 REAL,
                cv_folds INTEGER,
                seed INTEGER,
                seq_len INTEGER,
                training_rows INTEGER,
                training_unique INTEGER,
                temperatures TEXT,
                selection_score REAL,
                accepted INTEGER,
                metrics_json TEXT,
                selected_model TEXT,
                error TEXT,
                worker_pid INTEGER,
                created_at TIMESTAMP,
                completed_at TIMESTAMP
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS predictor_job_cv (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT,
                fold INTEGER,
                target TEXT,
                model_id TEXT,
                r2 REAL,
                mae REAL,
                spearman REAL,
                rec_at_b REAL
            )
        """)
        conn.commit()


def _ensure_inference_filter_columns(conn: sqlite3.Connection) -> None:
    """ALTER idempotente. Comprueba PRAGMA table_info antes de agregar columnas."""
    additions = {
        "inference_jobs": {
            "predictor_id": "TEXT",
            "filter_mode": "TEXT",
            "keep_frac": "REAL",
            "candidates_total": "INTEGER",
            "candidates_selected": "INTEGER",
            "alphafold_runs": "INTEGER",
        },
        "inference_jobs_records": {
            "pred_ptm": "REAL",
            "pred_i_ptm": "REAL",
            "filter_score": "REAL",
            "selected": "INTEGER",
            "is_validation": "INTEGER",
        },
    }
    for table, columns in additions.items():
        existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, col_type in columns.items():
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {col_type}")


def run_status_exists(run_id: str, task: str) -> bool:
    """Return True if a row exists for (run_id, task)."""
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        cur = conn.execute(
            "SELECT 1 FROM run_status WHERE run_id = ? AND task = ?",
            (run_id, task),
        )
        return cur.fetchone() is not None


def run_status_insert(
    run_id: str,
    task: str,
    status: str,
    error_details: Optional[str] = None,
    output_pdbs: Optional[str] = None,
    output_csv: Optional[str] = None,
    output_fasta: Optional[str] = None,
) -> None:
    """Insert a run status row (created_at set to now)."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "INSERT INTO run_status (run_id, task, status, error_details, output_pdbs, output_csv, output_fasta, created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (run_id, task, status, error_details, output_pdbs, output_csv, output_fasta, now, now),
        )
        conn.commit()


def run_status_update(
    run_id: str,
    task: str,
    status: str,
    error_details: Optional[str] = None,
    output_pdbs: Optional[str] = None,
    output_csv: Optional[str] = None,
    output_fasta: Optional[str] = None,
) -> None:
    """Update status (and optionally error_details, output_pdbs, output_csv, output_fasta) for (run_id, task)."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "UPDATE run_status SET status = ?, error_details = ?, output_pdbs = ?, output_csv = ?, output_fasta = ?, updated_at = ? WHERE run_id = ? AND task = ?",
            (status, error_details, output_pdbs, output_csv, output_fasta, now, run_id, task),
        )
        conn.commit()


def run_status_set_worker_pid(run_id: str, task: str, pid: int) -> None:
    """Remember the worker PID so a restart can tell a live run from an orphan."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "UPDATE run_status SET worker_pid = ?, updated_at = ? WHERE run_id = ? AND task = ?",
            (pid, now, run_id, task),
        )
        conn.commit()


def _worker_still_running(pid: Optional[int], run_id: str) -> bool:
    """True when pid is alive and its command line still belongs to this run_id."""
    if pid is None or int(pid) <= 0:
        return False
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process(int(pid))
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        cmdline = " ".join(proc.cmdline())
    except (psutil.Error, OSError):
        return False
    return run_id in cmdline


def mark_orphaned_runs(db_path: Optional[Path] = None) -> list[str]:
    """Mark RUNNING rows whose worker process is gone. Returns affected run_ids."""
    path = db_path if db_path is not None else get_run_status_db_path()
    if not path.is_file():
        return []
    marked: list[str] = []
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(
                "SELECT run_id, task, worker_pid FROM run_status WHERE status = ?",
                (STATUS_RUNNING,),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        for row in rows:
            if _worker_still_running(row["worker_pid"], row["run_id"]):
                continue
            conn.execute(
                """UPDATE run_status
                   SET status = ?, error_details = ?, updated_at = ?
                   WHERE run_id = ? AND task = ? AND status = ?""",
                (STATUS_ERROR, ORPHAN_ERROR, now, row["run_id"], row["task"], STATUS_RUNNING),
            )
            if row["task"] == TASK_PREDICTOR_TRAIN:
                try:
                    conn.execute(
                        """UPDATE predictor_jobs
                           SET status = ?, error = ?, completed_at = ?
                           WHERE run_id = ? AND status = ?""",
                        (STATUS_ERROR, ORPHAN_ERROR, now, row["run_id"], STATUS_RUNNING),
                    )
                except sqlite3.OperationalError:
                    pass
            marked.append(row["run_id"])
        conn.commit()
    if marked:
        logger.info("Marked orphaned runs ERROR: %s", marked)
    return marked


def run_status_get(run_id: str, task: str) -> Optional[dict]:
    """Return the row for (run_id, task) as dict, or None if not found."""
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT run_id, task, status, error_details, output_pdbs, output_csv, output_fasta, created_at, updated_at FROM run_status WHERE run_id = ? AND task = ?",
            (run_id, task),
        )
        row = cur.fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("output_pdbs"):
            try:
                d["output_pdbs"] = json.loads(d["output_pdbs"])
            except (TypeError, json.JSONDecodeError):
                pass
        return d


BATCH_SIZE_MPNN = 50


def mpnn_summary_get(run_id: str) -> Optional[dict]:
    """Return mpnn_run_summary row for run_id, or None."""
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT run_id, param_details, fasta_content, best_pdb_content, created_at FROM mpnn_run_summary WHERE run_id = ?",
            (run_id,),
        )
        row = cur.fetchone()
        if not row:
            return None
        d = dict(row)
        if d.get("param_details"):
            try:
                d["param_details"] = json.loads(d["param_details"])
            except (TypeError, json.JSONDecodeError):
                pass
        return d


def mpnn_detail_count(run_id: str) -> int:
    """Return number of detail rows for run_id."""
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        cur = conn.execute("SELECT COUNT(*) FROM mpnn_run_detail WHERE run_id = ?", (run_id,))
        return cur.fetchone()[0]


def mpnn_detail_get_batch(run_id: str, batch: int, batch_size: int = BATCH_SIZE_MPNN) -> list[dict]:
    """Return one batch of mpnn_run_detail rows for run_id (0-based batch index)."""
    path = get_run_status_db_path()
    offset = batch * batch_size
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            "SELECT id, run_id, n, design, mpnn, plddt, ptm, i_ptm, pae, rmsd, seq, pdb_content, created_at FROM mpnn_run_detail WHERE run_id = ? ORDER BY n LIMIT ? OFFSET ?",
            (run_id, batch_size, offset),
        )
        return [dict(row) for row in cur.fetchall()]


def inference_insert_job(run_id: str, status: str, error_details: Optional[str] = None) -> None:
    """Insert or update a row in inference_jobs."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            INSERT INTO inference_jobs (run_id, status, error_details, created_at, completed_at)
            VALUES (?, ?, ?, ?, NULL)
            ON CONFLICT(run_id) DO UPDATE SET status = excluded.status, error_details = excluded.error_details
            """,
            (run_id, status, error_details, now),
        )
        conn.commit()


def inference_update_job_completed(run_id: str, status: str, error_details: Optional[str] = None) -> None:
    """Mark inference job as completed or error."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "UPDATE inference_jobs SET status = ?, error_details = ?, completed_at = ? WHERE run_id = ?",
            (status, error_details, now, run_id),
        )
        conn.commit()


def inference_insert_record(
    run_id: str,
    n: int,
    seq: Optional[str],
    mpnn: Optional[float],
    plddt: Optional[float],
    ptm: Optional[float],
    i_ptm: Optional[float],
    pae: Optional[float],
    rmsd: Optional[float],
) -> None:
    """Insert one record row for inference job."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            INSERT INTO inference_jobs_records
                (run_id, n, seq, mpnn, plddt, ptm, i_ptm, predicted_ptm, predicted_i_ptm, pae, rmsd, status, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                n,
                seq,
                mpnn,
                plddt,
                ptm,
                i_ptm,
                None,  # predicted_ptm
                None,  # predicted_i_ptm
                pae,
                rmsd,
                "PENDING",
                now,
                now,
            ),
        )
        conn.commit()


def inference_update_record_metrics(
    record_id: int,
    predicted_ptm: Optional[float],
    predicted_i_ptm: Optional[float],
    status: str,
) -> None:
    """Update predicted_ptm/predicted_i_ptm and status for one inference record."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "UPDATE inference_jobs_records SET predicted_ptm = ?, predicted_i_ptm = ?, status = ?, updated_at = ? WHERE id = ?",
            (predicted_ptm, predicted_i_ptm, status, now, record_id),
        )
        conn.commit()


def inference_update_record_af_metrics(
    record_id: int,
    plddt: Optional[float],
    ptm: Optional[float],
    i_ptm: Optional[float],
    pae: Optional[float],
    rmsd: Optional[float],
) -> None:
    """Update AF metrics for one inference record."""
    path = get_run_status_db_path()
    now = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            "UPDATE inference_jobs_records SET plddt = ?, ptm = ?, i_ptm = ?, pae = ?, rmsd = ?, updated_at = ? WHERE id = ?",
            (plddt, ptm, i_ptm, pae, rmsd, now, record_id),
        )
        conn.commit()


def run_script(
    script: Path,
    args: list[str],
    timeout: int = STEP_TIMEOUT,
    run_id: Optional[str] = None,
) -> tuple[int, str, str]:
    """Run a Python script from /workspace; return (returncode, stdout, stderr)."""
    if not script.exists():
        raise HTTPException(
            status_code=500,
            detail=f"Script not found: {script}. Ensure repo is copied into the container.",
        )
    cmd = ["python3", str(script)] + args
    logger.info("run_script cmd=%s", " ".join(cmd))
    run_log = get_logger(run_id, "api.py") if run_id else None
    if run_log:
        run_log.info("run_script starting: %s", " ".join(cmd))
    env = run_env_for_child(run_id) if run_id else None
    try:
        import time as _time

        t0 = _time.time()
        proc = subprocess.run(
            cmd,
            cwd=str(WORKSPACE),
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if run_log:
            log_subprocess_result(
                run_log, proc, cmd, label=script.name, elapsed_sec=_time.time() - t0
            )
        if proc.returncode != 0:
            logger.info("run_script FAILED returncode=%d stderr=%s", proc.returncode, proc.stderr)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except subprocess.TimeoutExpired:
        if run_log:
            run_log.error("run_script TIMEOUT after %s seconds: %s", timeout, " ".join(cmd))
        logger.info("run_script TIMEOUT cmd=%s", " ".join(cmd))
        return -1, "", "Step timed out"
    except Exception as e:
        if run_log:
            run_log.exception("run_script exception: %s", e)
        logger.info("run_script EXCEPTION cmd=%s error=%s", " ".join(cmd), e)
        return -1, "", str(e)


# --- Request/Response models ---


class RFdiffusionParams(BaseModel):
    run_id: Optional[str] = Field(
        default=None,
        description="Unique run ID; generated via UUID if omitted; must not already exist for RD_DIFFUSION",
    )
    run_name: str = Field(default="pipeline_run", description="Job name; used for output filenames")
    pdb_content: Optional[str] = Field(default=None, description="Full PDB file content (text); if set, used instead of pdb ID")
    contigs: str = "12-15/0 R311-337"
    pdb: str = "4Z18"
    iterations: int = 30
    num_designs: int = 1
    hotspot: str = "R312,R313,R314,R315"
    chain_to_remove: str = "P"
    symmetry: str = ""
    symmetry_order: str = ""
    chains: str = ""


class MPNNParams(BaseModel):
    run_id: Optional[str] = Field(default=None, description="If set, run async and store status in DB (task MPNN+RF_DIFFUSION)")
    run_name: str = Field(default="pipeline_run", description="Name for output folder (outputs/{run_name}/)")
    pdb_content: Optional[str] = Field(default=None, description="Full PDB file content (text); if set, saved and used as input instead of input_pdb path")
    input_pdb: Optional[str] = Field(default=None, description="Path to input PDB (default: outputs/{run_name}_0.pdb); ignored if pdb_content is set")
    contigs: str = "20-20/0 R30-127/R138-336/R345-400"
    num_seqs: int = 16
    design_num: int = 0
    use_alphafold: bool = False
    copies: int = 1
    initial_guess: bool = False
    num_recycles: int = 1
    use_multimer: bool = True
    rm_aa: str = "C"
    mpnn_sampling_temp: float = 0.1
    num_designs: int = 1
    seed: Optional[int] = Field(default=None, description="Base MPNN sampling seed; omit to keep current randomness")
    exclude_binder_seqs: Optional[list[str]] = Field(
        default=None,
        description="Binder sequences already stored for this backbone; skipped before AlphaFold",
    )
    max_attempts: Optional[int] = Field(
        default=None,
        description="Stop sampling after this many attempts; the core uses num_seqs*20 when omitted",
    )


class InferenceParams(BaseModel):
    run_id: Optional[str] = Field(default=None, description="If set, run async and store status in DB (task MPNN+RF_DIFFUSION)")
    run_name: str = Field(default="pipeline_run", description="Name for output folder (outputs/{run_name}/)")
    pdb_content: Optional[str] = Field(default=None, description="Full PDB file content (text); if set, saved and used as input instead of input_pdb path")
    input_pdb: Optional[str] = Field(default=None, description="Path to input PDB (default: outputs/{run_name}_0.pdb); ignored if pdb_content is set")
    contigs: str = "20-20/0 R30-127/R138-336/R345-400"
    num_seqs: int = 16
    design_num: int = 0
    use_alphafold: bool = False
    copies: int = 1
    initial_guess: bool = False
    num_recycles: int = 1
    use_multimer: bool = True
    rm_aa: str = "C"
    mpnn_sampling_temp: float = 0.1
    num_designs: int = 1
    predictor_id: Optional[str] = None
    keep_frac: Optional[float] = None
    keep_min: Optional[int] = None
    filter_mode: str = "top_frac"
    score_threshold: Optional[float] = None
    seed: Optional[int] = Field(default=None, description="Base MPNN sampling seed; honored on the predictor_id path")
    exclude_binder_seqs: Optional[list[str]] = Field(
        default=None,
        description="Binder sequences already stored; skipped before scoring when predictor_id is set",
    )
    max_attempts: Optional[int] = Field(
        default=None,
        description="Stop unique sampling after this many attempts; the core uses num_seqs*20 when omitted",
    )
    validation_frac: Optional[float] = Field(
        default=None,
        description="Fraction of all candidates drawn from the rejects and sent to AlphaFold as is_validation. Omitted with predictor_id means 0.05; explicit 0 disables it.",
    )

class TrainRecord(BaseModel):
    seq: str
    ptm: float
    i_ptm: float
    mpnn: float
    temperature: float
    pae: Optional[float] = None
    i_pae: Optional[float] = None
    plddt: Optional[float] = None
    rmsd: Optional[float] = None


class TrainPredictorParams(BaseModel):
    run_id: str
    predictor_id: Optional[str] = None
    records: list[TrainRecord]
    targets: list[str] = Field(default_factory=lambda: ["ptm", "i_ptm"])
    kind: str = Field(default_factory=lambda: os.environ.get("PREDICTOR_DEFAULT_KIND", "h2o_automl"))
    top_frac: float = 0.10
    budget_frac: float = 0.10
    min_rec_at_10: float = 0.6
    cv_folds: int = 5
    seed: int = 42
    automl: dict = Field(default_factory=dict)
    overwrite: bool = False
    acceptance_target: str = "i_ptm"
    learning_curve: bool = True


class RosettaParams(BaseModel):
    run_id: Optional[str] = Field(default=None, description="Run ID for centralized logging; generated if omitted")
    run_name: str = Field(default="pipeline_run", description="Must match step 1 and 2 run_name")


class PipelineParams(BaseModel):
    """Parameters for full pipeline (one run_name used for all steps)."""
    run_name: str = Field(default_factory=lambda: f"run_{uuid.uuid4().hex[:8]}", description="Unique job name")
    # Step 1
    contigs_rfdiffusion: str = "12-15/0 R311-337"
    pdb: str = "6B3J"
    iterations: int = 30
    num_designs: int = 1
    hotspot: str = "R312,R313,R314,R315"
    chain_to_remove: str = "P"
    # Step 2
    contigs_mpnn: str = "20-20/0 R30-127/R138-336/R345-400"
    num_seqs: int = 16
    use_alphafold: bool = False
    # Step 3 uses same run_name
    timeout_per_step: int = Field(default=7200, description="Timeout per step in seconds")


# --- Endpoints ---


def _java_status() -> tuple[bool, str | None]:
    import shutil
    import subprocess
    binary = shutil.which("java")
    if not binary:
        return False, None
    try:
        proc = subprocess.run([binary, "-version"], capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return False, None
    line = (proc.stderr or proc.stdout or "").splitlines()
    return True, (line[0] if line else None)


def _predictors_dir_writable() -> bool:
    from predictor.store import predictor_root
    path = predictor_root()
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except OSError:
        return False


@app.get("/health")
def health():
    """Check API, workspace and whether this instance can train an H2O predictor."""
    logger.info("GET /health")
    from predictor.registry import available_kinds
    scripts_ok = SCRIPT_RFDIFFUSION.exists() and SCRIPT_MPNN.exists() and SCRIPT_ROSETTA.exists()
    java_ok, java_version = _java_status()
    return {
        "status": "ok",
        "workspace": str(WORKSPACE),
        "repo_copied": REPO.exists(),
        "scripts_available": scripts_ok,
        "predictors_dir_writable": _predictors_dir_writable(),
        "java_available": java_ok,
        "java_version": java_version,
        "available_predictor_kinds": available_kinds(),
    }


@app.get("/hello")
def hello():
    """Simple GET endpoint to test network config. Returns hello world."""
    logger.info("GET /hello")
    return {"message": "hello world"}


@app.get("/metrics/system")
def system_metrics():
    """Host and in-flight run metrics. Non-blocking; safe to poll."""
    logger.info("GET /metrics/system")
    return collect_system_metrics(db_path=get_run_status_db_path(), disk_path=OUTPUTS)


@app.get("/logs")
def list_logs():
    """List all available per-run log files."""
    LOGS.mkdir(parents=True, exist_ok=True)
    return {"logs": list_run_logs(), "log_dir": str(LOGS)}


@app.get("/logs/{run_id}")
def get_run_log(
    run_id: str,
    tail: Optional[int] = Query(default=None, ge=1, description="Return only the last N lines"),
    offset: int = Query(default=0, ge=0, description="Skip the first N lines"),
):
    """Return the centralized log content for a run_id."""
    try:
        return read_log_content(run_id, tail=tail, offset=offset)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.on_event("startup")
def startup():
    init_run_status_db()
    mark_orphaned_runs()


@app.post("/run/rfdiffusion")
def run_rfdiffusion(params: RFdiffusionParams):
    """Run step 1: RFdiffusion backbone generation (async). Status stored in DB; poll GET /run/rfdiffusion/status/{run_id}."""
    run_id = resolve_run_id(params.run_id)
    LOGS.mkdir(parents=True, exist_ok=True)
    run_log = get_logger(run_id, "api.py")
    run_log.info("POST /run/rfdiffusion started")
    run_log.info("Request parameters: %s", params.dict())
    run_log.info("Centralized log file: %s", get_log_path(run_id))

    if run_status_exists(run_id, TASK_RD_DIFFUSION):
        run_log.warning("Duplicate run_id rejected: %s", run_id)
        raise HTTPException(status_code=409, detail=f"run_id '{run_id}' already exists for task {TASK_RD_DIFFUSION}")
    run_status_insert(run_id, TASK_RD_DIFFUSION, STATUS_RUNNING)
    run_log.info("run_status inserted: task=%s status=%s", TASK_RD_DIFFUSION, STATUS_RUNNING)

    pdb_arg = params.pdb
    if params.pdb_content and params.pdb_content.strip():
        pdb_path = OUTPUTS / f"{run_id}_input.pdb"
        pdb_path.write_text(params.pdb_content.strip(), encoding="utf-8")
        pdb_arg = str(pdb_path)
        run_log.info("Input PDB written from pdb_content: %s", pdb_path)

    args = [
        "--run_id", run_id,
        "--run_status_db", str(get_run_status_db_path()),
        "--run_name", params.run_name,
        "--contigs", params.contigs,
        "--pdb", pdb_arg,
        "--iterations", str(params.iterations),
        "--num_designs", str(params.num_designs),
        "--hotspot", params.hotspot,
        "--chain_to_remove", params.chain_to_remove or "",
    ]
    if params.symmetry:
        args.extend(["--symmetry", params.symmetry])
    if params.symmetry_order:
        args.extend(["--symmetry_order", params.symmetry_order])
    if params.chains:
        args.extend(["--chains", params.chains])

    if not SCRIPT_RFDIFFUSION.exists():
        run_status_update(run_id, TASK_RD_DIFFUSION, STATUS_ERROR, error_details="Script not found")
        run_log.error("Script not found: %s", SCRIPT_RFDIFFUSION)
        raise HTTPException(status_code=500, detail=f"Script not found: {SCRIPT_RFDIFFUSION}")
    cmd = ["python3", str(SCRIPT_RFDIFFUSION)] + args
    run_log.info("Launching subprocess: %s", " ".join(cmd))
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(WORKSPACE),
            env=run_env_for_child(run_id),
        )
        run_status_set_worker_pid(run_id, TASK_RD_DIFFUSION, proc.pid)
        run_log.info("Subprocess started (async) pid=%s; child inherits RUN_ID=%s LOG_DIR=%s", proc.pid, run_id, LOGS)
    except Exception:
        run_log.exception("Failed to launch subprocess")
        run_status_update(run_id, TASK_RD_DIFFUSION, STATUS_ERROR, error_details="Failed to launch worker")
        raise
    run_log.info("POST /run/rfdiffusion accepted run_id=%s", run_id)
    return {"status": "accepted", "run_id": run_id, "log_file": str(get_log_path(run_id))}


@app.get("/run/rfdiffusion/status/{run_id}")
def rfdiffusion_status(run_id: str):
    """Get RFdiffusion run status by run_id. When COMPLETED, includes PDB content of backbones; when ERROR, includes error_details."""
    logger.info("GET /run/rfdiffusion/status/%s", run_id)
    run_log = get_logger(run_id, "api.py")
    run_log.info("GET /run/rfdiffusion/status/%s", run_id)
    row = run_status_get(run_id, TASK_RD_DIFFUSION)
    if row is None:
        run_log.warning("No run found for run_id=%s", run_id)
        raise HTTPException(status_code=404, detail=f"No run found for run_id '{run_id}'")
    response = dict(row)
    run_log.info("Status response: status=%s", response.get("status"))
    if response.get("status") == STATUS_COMPLETED and response.get("output_pdbs") and isinstance(response["output_pdbs"], dict):
        content = {}
        for key, path in response["output_pdbs"].items():
            p = Path(path) if isinstance(path, str) else None
            if p and p.exists():
                try:
                    content[key] = p.read_text(encoding="utf-8")
                    run_log.info("Attached PDB content for key=%s path=%s", key, p)
                except Exception:
                    run_log.exception("Failed to read PDB for key=%s path=%s", key, p)
                    content[key] = None
            else:
                run_log.warning("PDB path missing for key=%s path=%s", key, path)
                content[key] = None
        response["output_pdbs_content"] = content
    response["log_file"] = str(get_log_path(run_id))
    return response


@app.post("/run/mpnn")
def run_mpnn(params: MPNNParams):
    """Run step 2: ProteinMPNN (optional AlphaFold). If run_id is set, runs async and stores status in DB (task MPNN+RF_DIFFUSION). Accepts pdb_content (raw PDB text) or input_pdb path."""
    run_id = resolve_run_id(params.run_id)
    LOGS.mkdir(parents=True, exist_ok=True)
    run_log = get_logger(run_id, "api.py")
    run_log.info("POST /run/mpnn started")
    run_log.info("Request parameters: %s", params.dict())

    input_pdb_arg: Optional[str] = None
    if params.pdb_content and params.pdb_content.strip():
        pdb_name = (run_id or params.run_name or "mpnn_input").strip()
        pdb_path = OUTPUTS / f"{pdb_name}_input.pdb"
        pdb_path.write_text(params.pdb_content.strip(), encoding="utf-8")
        input_pdb_arg = str(pdb_path)
        run_log.info("Input PDB written from pdb_content: %s", pdb_path)
    elif params.input_pdb and params.input_pdb.strip():
        input_pdb_arg = params.input_pdb.strip()
        run_log.info("Using input_pdb: %s", input_pdb_arg)

    args = [
        "--run_id", run_id,
        "--run_name", params.run_name,
        "--contigs", params.contigs,
        "--num_seqs", str(params.num_seqs),
        "--design_num", str(params.design_num),
        "--num_designs", str(params.num_designs),
        "--mpnn_sampling_temp", str(params.mpnn_sampling_temp),
    ]
    if params.seed is not None:
        args.extend(["--seed", str(params.seed)])
    if params.exclude_binder_seqs:
        exclude_path = OUTPUTS / f"{run_id}_exclude_seqs.txt"
        exclude_path.write_text(
            "\n".join(seq.strip() for seq in params.exclude_binder_seqs if seq and seq.strip()) + "\n",
            encoding="utf-8",
        )
        args.extend(["--exclude_seqs_file", str(exclude_path)])
        run_log.info("Excluding %d binder sequences before AlphaFold", len(params.exclude_binder_seqs))
    if params.max_attempts is not None:
        args.extend(["--max_attempts", str(params.max_attempts)])
    if input_pdb_arg:
        args.extend(["--input_pdb", input_pdb_arg])
    if params.use_alphafold:
        args.append("--use_alphafold")
    if params.initial_guess:
        args.append("--initial_guess")
    if params.use_multimer:
        args.append("--use_multimer")
    args.extend(["--copies", str(params.copies), "--num_recycles", str(params.num_recycles), "--rm_aa", params.rm_aa])

    async_mode = bool(params.run_id and params.run_id.strip())
    if async_mode:
        if run_status_exists(run_id, TASK_MPNN_RF_DIFFUSION):
            run_log.warning("Duplicate run_id rejected: %s", run_id)
            raise HTTPException(status_code=409, detail=f"run_id '{run_id}' already exists for task {TASK_MPNN_RF_DIFFUSION}")
        run_status_insert(run_id, TASK_MPNN_RF_DIFFUSION, STATUS_RUNNING)
        args.extend(["--run_status_db", str(get_run_status_db_path())])
        if not SCRIPT_MPNN.exists():
            run_status_update(run_id, TASK_MPNN_RF_DIFFUSION, STATUS_ERROR, error_details="Script not found")
            run_log.error("Script not found: %s", SCRIPT_MPNN)
            raise HTTPException(status_code=500, detail=f"Script not found: {SCRIPT_MPNN}")
        cmd = ["python3", str(SCRIPT_MPNN)] + args
        run_log.info("Launching subprocess (async): %s", " ".join(cmd))
        try:
            proc = subprocess.Popen(cmd, cwd=str(WORKSPACE), env=run_env_for_child(run_id))
            run_status_set_worker_pid(run_id, TASK_MPNN_RF_DIFFUSION, proc.pid)
            run_log.info("Subprocess started pid=%s; child inherits RUN_ID=%s", proc.pid, run_id)
        except Exception:
            run_log.exception("Failed to launch MPNN subprocess")
            run_status_update(run_id, TASK_MPNN_RF_DIFFUSION, STATUS_ERROR, error_details="Failed to launch worker")
            raise
        run_log.info("POST /run/mpnn accepted run_id=%s", run_id)
        return {"status": "accepted", "run_id": run_id, "log_file": str(get_log_path(run_id))}

    code, out, err = run_script(SCRIPT_MPNN, args, run_id=run_id)
    if code != 0:
        run_log.error("POST /run/mpnn (sync) FAILED returncode=%d", code)
        raise HTTPException(status_code=500, detail={"returncode": code, "stdout": out, "stderr": err})
    run_log.info("POST /run/mpnn (sync) completed successfully")
    return {
        "status": "ok",
        "run_id": run_id,
        "run_name": params.run_name,
        "log_file": str(get_log_path(run_id)),
        "stdout": out,
        "stderr": err,
    }


def _load_script_module(path: Path, name: str):
    if not path.exists():
        bundled = Path(__file__).resolve().parent.parent / "pipeline" / path.name
        if bundled.exists():
            path = bundled
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _filter_inference_with_predictor(run_id: str, params: "InferenceParams", run_log, input_pdb_arg: Optional[str]) -> None:
    """MPNN ya corrió. Puntúa con el predictor y lanza AlphaFold solo sobre los elegidos."""
    path = get_run_status_db_path()
    try:
        with sqlite3.connect(str(path)) as conn:
            _ensure_inference_filter_columns(conn)
            conn.commit()
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT id, seq, mpnn FROM inference_jobs_records WHERE run_id = ? ORDER BY n",
                (run_id,),
            ).fetchall()
        seqs = [row["seq"] or "" for row in rows]
        mpnn = np_array([float(row["mpnn"]) if row["mpnn"] is not None else 0.0 for row in rows])
        temperature = np_array([float(params.mpnn_sampling_temp)] * len(rows))
        inference_mod = _load_script_module(SCRIPT_INFERENCE_MODEL, "inference_filter")
        annotated = None
        if params.filter_mode == "none":
            annotated = inference_mod.apply_predictor_filter(
                seqs, mpnn, temperature, None, 0, "v1", "none", params.keep_frac, params.keep_min, params.score_threshold,
            )
        else:
            from predictor.store import load_predictor, predictor_dir

            manifest_path = Path(predictor_dir(params.predictor_id)) / "manifest.json"
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            predictor = load_predictor(params.predictor_id)
            annotated = inference_mod.apply_predictor_filter(
                seqs,
                mpnn,
                temperature,
                predictor,
                int(manifest["seq_len"]),
                str(manifest["feature_spec_version"]),
                params.filter_mode,
                params.keep_frac,
                params.keep_min,
                params.score_threshold,
            )
        holdout = params.validation_frac if params.validation_frac is not None else 0.05
        inference_mod.apply_validation_holdout(annotated, holdout, run_id)
        with sqlite3.connect(str(path)) as conn:
            for row, item in zip(rows, annotated):
                conn.execute(
                    """
                    UPDATE inference_jobs_records
                    SET pred_ptm = ?, pred_i_ptm = ?, filter_score = ?, selected = ?, is_validation = ?, updated_at = ?
                    WHERE id = ?
                    """,
                    (
                        item["pred_ptm"],
                        item["pred_i_ptm"],
                        item["filter_score"],
                        item["selected"],
                        item.get("is_validation") or 0,
                        datetime.now(timezone.utc).isoformat(),
                        row["id"],
                    ),
                )
            conn.commit()
        selected_rows = [row for row, item in zip(rows, annotated) if item["selected"]]
        alphafold_runs = _alphafold_selected_rows(run_id, params, run_log, input_pdb_arg, selected_rows)
        with sqlite3.connect(str(path)) as conn:
            conn.execute(
                """
                UPDATE inference_jobs
                SET predictor_id = ?, filter_mode = ?, keep_frac = ?,
                    candidates_total = ?, candidates_selected = ?, alphafold_runs = ?
                WHERE run_id = ?
                """,
                (
                    params.predictor_id,
                    params.filter_mode,
                    params.keep_frac,
                    len(rows),
                    len(selected_rows),
                    alphafold_runs,
                    run_id,
                ),
            )
            conn.commit()
        run_status_update(run_id, TASK_INFERENCE, STATUS_COMPLETED, error_details=None)
        inference_update_job_completed(run_id, STATUS_COMPLETED, None)
        run_log.info(
            "[INFERENCE] predictor filter done total=%d selected=%d alphafold=%d",
            len(rows),
            len(selected_rows),
            alphafold_runs,
        )
    except Exception as exc:
        msg = f"Inference predictor filter error: {exc}"
        run_log.exception("[INFERENCE] %s", msg)
        run_status_update(run_id, TASK_INFERENCE, STATUS_ERROR, error_details=msg)
        inference_update_job_completed(run_id, STATUS_ERROR, msg)


def np_array(values: list[float]):
    import numpy as np

    return np.asarray(values, dtype=np.float64)


def _alphafold_selected_rows(run_id: str, params, run_log, input_pdb_arg: Optional[str], selected_rows: list) -> int:
    """AlphaFold solo sobre las filas elegidas. Devuelve cuántas corridas intentó."""
    module = _load_script_module(PIPELINE / "2_run_mpnn_af.py", "mpnn_af_filter")
    if module is None or not hasattr(module, "run_alphafold_only"):
        run_log.info("[INFERENCE] AlphaFold-only step skipped: run_alphafold_only not available")
        return 0
    ran = 0
    for rec in selected_rows:
        seq = rec["seq"]
        if not seq:
            continue
        mpnn_val = rec["mpnn"]
        energy_score = float(mpnn_val) if mpnn_val is not None else 0.0
        ran += 1
        try:
            metrics = module.run_alphafold_only(
                run_name=params.run_name,
                seq=seq,
                mpnn_score=energy_score,
                contigs=params.contigs,
                pdb_file=input_pdb_arg,
                copies=params.copies,
                initial_guess=params.initial_guess,
                num_recycles=params.num_recycles,
                use_multimer=params.use_multimer,
                rm_aa=params.rm_aa,
                run_id=run_id,
                logger=run_log,
            )
            inference_update_record_af_metrics(
                rec["id"],
                metrics.get("plddt"),
                metrics.get("ptm"),
                metrics.get("i_ptm"),
                metrics.get("pae"),
                metrics.get("rmsd"),
            )
        except Exception as exc:
            run_log.exception("[INFERENCE] Error running run_alphafold_only for record %s: %s", rec["id"], exc)
    return ran


def _run_inference_pipeline_worker(run_id: str, params_dict: dict) -> None:
    """
    Background worker for /run/inference.
    1) Ejecuta 2_run_mpnn_af.py sin AlphaFold (num_seqs * 10) y copia resultados a inference_jobs_records.
    2) Para cada secuencia, llama a 4_run_inference.py para obtener ptm e iptm, decide VIABLE / NO_VIABLE.
    3) Marca el job como COMPLETED o ERROR.
    """
    run_log = get_logger(run_id, "api.py")
    try:
        run_log.info("[INFERENCE] Starting inference pipeline for run_id=%s", run_id)
        params = InferenceParams(**params_dict)

        # Preparar input PDB si viene en el request
        input_pdb_arg: Optional[str] = None
        if params.pdb_content and params.pdb_content.strip():
            pdb_name = (run_id or params.run_name or "inference_input").strip()
            pdb_path = OUTPUTS / f"{pdb_name}_input.pdb"
            pdb_path.write_text(params.pdb_content.strip(), encoding="utf-8")
            input_pdb_arg = str(pdb_path)
        elif params.input_pdb and params.input_pdb.strip():
            input_pdb_arg = params.input_pdb.strip()

        # 1) Ejecutar MPNN (solo ProteinMPNN, sin AlphaFold)
        mpnn_run_id = f"{run_id}_MPNN"

        # Registrar run de MPNN en run_status para que 2_run_mpnn_af pueda actualizarlo
        if not run_status_exists(mpnn_run_id, TASK_MPNN_RF_DIFFUSION):
            run_status_insert(mpnn_run_id, TASK_MPNN_RF_DIFFUSION, STATUS_RUNNING)

        mpnn_args = [
            "--run_name", params.run_name,
            "--contigs", params.contigs,
            "--num_seqs", str(params.num_seqs),
            "--design_num", str(params.design_num),
            "--num_designs", str(params.num_designs),
            "--mpnn_sampling_temp", str(params.mpnn_sampling_temp),
        ]
        if input_pdb_arg:
            mpnn_args.extend(["--input_pdb", input_pdb_arg])
        # Forzar sin AlphaFold: no agregar --use_alphafold
        if params.initial_guess:
            mpnn_args.append("--initial_guess")
        if params.use_multimer:
            mpnn_args.append("--use_multimer")
        mpnn_args.extend([
            "--copies", str(params.copies),
            "--num_recycles", str(params.num_recycles),
            "--rm_aa", params.rm_aa,
        ])
        # El camino ESM2 (sin predictor_id) no deduplica. Con predictor se muestrean secuencias únicas
        # y AlphaFold corre después, solo sobre las elegidas.
        if params.predictor_id:
            mpnn_args.append("--sample_only")
            if params.seed is not None:
                mpnn_args.extend(["--seed", str(params.seed)])
            if params.exclude_binder_seqs:
                exclude_path = OUTPUTS / f"{mpnn_run_id}_exclude_seqs.txt"
                exclude_path.write_text(
                    "\n".join(seq.strip() for seq in params.exclude_binder_seqs if seq and seq.strip()) + "\n",
                    encoding="utf-8",
                )
                mpnn_args.extend(["--exclude_seqs_file", str(exclude_path)])
            if params.max_attempts is not None:
                mpnn_args.extend(["--max_attempts", str(params.max_attempts)])

        mpnn_args = ["--run_id", mpnn_run_id, "--run_status_db", str(get_run_status_db_path())] + mpnn_args

        run_log.info("[INFERENCE] Running MPNN-only step for run_id=%s (effective_num_seqs=%d)", run_id, params.num_seqs)
        code, out, err = run_script(SCRIPT_MPNN, mpnn_args, run_id=run_id)
        if code != 0:
            msg = f"MPNN step failed: returncode={code}, stderr={err}"
            run_log.error("[INFERENCE] ERROR in MPNN-only step: %s", msg)
            run_status_update(run_id, TASK_INFERENCE, STATUS_ERROR, error_details=msg)
            inference_update_job_completed(run_id, STATUS_ERROR, msg)
            return

        # 1.b) Copiar resultados desde mpnn_run_detail a inference_jobs_records
        # En este modo (sin AlphaFold) solo confiamos en seq y mpnn; el resto de métricas se deja en NULL.
        total_records = mpnn_detail_count(mpnn_run_id)
        run_log.info("[INFERENCE] MPNN-only produced %d records for mpnn_run_id=%s", total_records, mpnn_run_id)
        if total_records > 0:
            total_batches = (total_records + BATCH_SIZE_MPNN - 1) // BATCH_SIZE_MPNN
            for batch in range(total_batches):
                rows = mpnn_detail_get_batch(mpnn_run_id, batch, BATCH_SIZE_MPNN)
                for row in rows:
                    n = row.get("n")
                    if n is None:
                        continue
                    seq = row.get("seq")
                    mpnn_val = row.get("mpnn")
                    # Debug/EDA: log generated sequence and its ProteinMPNN score before saving
                    run_log.info("[MPNN] run_id=%s n=%s mpnn=%s seq=%s", run_id, n, mpnn_val, seq)

                    inference_insert_record(
                        run_id,
                        int(n),
                        seq,
                        mpnn_val,
                        None,  # plddt
                        None,  # ptm
                        None,  # i_ptm
                        None,  # pae
                        None,  # rmsd
                    )

        run_log.info("[INFERENCE] Saved initial inference records")
        if params.predictor_id:
            _filter_inference_with_predictor(run_id, params, run_log, input_pdb_arg)
            return
        run_log.info("[INFERENCE] starting surrogate inference (4_run_inference.py)")

        # 2) Para cada registro, llamar a 4_run_inference.py para obtener ptm / iptm (predicciones del modelo surrogate)
        path = get_run_status_db_path()
        with sqlite3.connect(str(path)) as conn:
            conn.row_factory = sqlite3.Row
            cur = conn.execute(
                "SELECT id, seq, mpnn FROM inference_jobs_records WHERE run_id = ? ORDER BY n",
                (run_id,),
            )
            rows = cur.fetchall()

        for rec in rows:
            rec_id = rec["id"]
            seq = rec["seq"]
            mpnn_val = rec["mpnn"]
            if not seq:
                run_log.info("[INFERENCE] Skipping record id=%s: empty sequence", rec_id)
                inference_update_record_metrics(rec_id, None, None, "NO_VIABLE")
                continue
            energy_score = float(mpnn_val) if mpnn_val is not None else 0.0
            run_log.info(
                "[INFERENCE] Input -> record_id=%s mpnn=%s energy_score=%s seq=%s",
                rec_id, mpnn_val, energy_score, seq,
            )

            code_inf, out_inf, err_inf = run_script(
                SCRIPT_INFERENCE_MODEL,
                ["--run_id", run_id, seq, str(energy_score)],
                run_id=run_id,
            )
            run_log.info(
                "[INFERENCE] Script raw output -> record_id=%s returncode=%d stdout=%r stderr=%r",
                rec_id, code_inf, out_inf, err_inf,
            )
            ptm_inf: Optional[float] = None
            i_ptm_inf: Optional[float] = None
            if code_inf == 0 and out_inf.strip():
                try:
                    data = ast.literal_eval(out_inf.strip())
                    ptm_inf = float(data.get("ptm")) if data.get("ptm") is not None else None
                    i_ptm_inf = float(data.get("iptm")) if data.get("iptm") is not None else None
                    run_log.info(
                        "[INFERENCE] Parsed output -> record_id=%s ptm=%s i_ptm=%s",
                        rec_id, ptm_inf, i_ptm_inf,
                    )
                except Exception:
                    run_log.warning("[INFERENCE] could not parse inference output for record id=%s: %r", rec_id, out_inf)
                    ptm_inf = None
                    i_ptm_inf = None
            else:
                run_log.error("[INFERENCE] Surrogate inference failed for record id=%s: returncode=%d stderr=%s", rec_id, code_inf, err_inf)

            if ptm_inf is not None and i_ptm_inf is not None and ptm_inf >= 0.2 and i_ptm_inf >= 0.2:
                status = "VIABLE"
            else:
                status = "NO_VIABLE"
            inference_update_record_metrics(rec_id, ptm_inf, i_ptm_inf, status)

        run_log.info("[INFERENCE] Finished surrogate inference, starting AlphaFold-only for VIABLE sequences")

        # 3) Para cada secuencia VIABLE, ejecutar AlphaFold-only para obtener métricas estructurales reales
        #    y guardarlas en las columnas plddt, ptm, i_ptm, pae, rmsd.
        try:
            mpnn_af_path = PIPELINE / "2_run_mpnn_af.py"
            spec = importlib.util.spec_from_file_location("mpnn_af_module", str(mpnn_af_path))
            mpnn_af_module = None
            if spec and spec.loader:
                mpnn_af_module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mpnn_af_module)  # type: ignore[assignment]
        except Exception as e:
            run_log.exception("[INFERENCE] Could not load 2_run_mpnn_af.py for AlphaFold-only: %s", e)
            mpnn_af_module = None

        if mpnn_af_module and hasattr(mpnn_af_module, "run_alphafold_only"):
            with sqlite3.connect(str(path)) as conn:
                conn.row_factory = sqlite3.Row
                cur = conn.execute(
                    "SELECT id, seq, mpnn FROM inference_jobs_records WHERE run_id = ? AND status = 'VIABLE' ORDER BY n",
                    (run_id,),
                )
                viable_rows = cur.fetchall()

            run_log.info("[INFERENCE] Found %d VIABLE records for AlphaFold-only", len(viable_rows))

            for rec in viable_rows:
                rec_id = rec["id"]
                seq = rec["seq"]
                mpnn_val = rec["mpnn"]
                if not seq:
                    continue
                energy_score = float(mpnn_val) if mpnn_val is not None else 0.0

                try:
                    metrics = mpnn_af_module.run_alphafold_only(  # type: ignore[attr-defined]
                        run_name=params.run_name,
                        seq=seq,
                        mpnn_score=energy_score,
                        contigs=params.contigs,
                        pdb_file=input_pdb_arg,
                        copies=params.copies,
                        initial_guess=params.initial_guess,
                        num_recycles=params.num_recycles,
                        use_multimer=params.use_multimer,
                        rm_aa=params.rm_aa,
                        run_id=run_id,
                        logger=run_log,
                    )
                    inference_update_record_af_metrics(
                        rec_id,
                        metrics.get("plddt"),
                        metrics.get("ptm"),
                        metrics.get("i_ptm"),
                        metrics.get("pae"),
                        metrics.get("rmsd"),
                    )
                except Exception as e:
                    run_log.exception("[INFERENCE] Error running run_alphafold_only for record %s: %s", rec_id, e)
        else:
            run_log.info("[INFERENCE] AlphaFold-only step skipped: run_alphafold_only not available")

        run_status_update(run_id, TASK_INFERENCE, STATUS_COMPLETED, error_details=None)
        inference_update_job_completed(run_id, STATUS_COMPLETED, None)
        run_log.info("[INFERENCE] Pipeline completed successfully")
    except Exception as e:
        msg = f"Inference pipeline error: {e}"
        run_log.exception("[INFERENCE] FATAL ERROR: %s", e)
        try:
            run_status_update(run_id, TASK_INFERENCE, STATUS_ERROR, error_details=msg)
            inference_update_job_completed(run_id, STATUS_ERROR, msg)
        except Exception:
            pass


@app.post("/run/inference")
def run_inference(params: InferenceParams):
    """
    Orchestrate inference pipeline asynchronously.
    - Registers job in run_status (task INFERENCE) and inference_jobs.
    - Returns immediately with 200.
    - Background worker runs MPNN (no AlphaFold), 4_run_inference per sequence,
      updates inference_jobs_records and marks job as completed.
    """
    run_id = resolve_run_id(params.run_id or f"inference_{uuid.uuid4().hex[:8]}")
    LOGS.mkdir(parents=True, exist_ok=True)
    run_log = get_logger(run_id, "api.py")
    run_log.info("POST /run/inference started")
    run_log.info("Request parameters: %s", params.dict())

    if params.predictor_id:
        _predictor_id_or_400(params.predictor_id)
        if params.filter_mode not in ("top_frac", "threshold", "none"):
            raise HTTPException(status_code=400, detail=f"filter_mode inválido: {params.filter_mode}")
        if params.filter_mode == "top_frac" and params.keep_frac is None:
            raise HTTPException(status_code=400, detail="filter_mode=top_frac requiere keep_frac")
        if params.filter_mode == "threshold" and params.score_threshold is None:
            raise HTTPException(status_code=400, detail="filter_mode=threshold requiere score_threshold")
        from predictor.store import predictor_dir

        if not (Path(predictor_dir(params.predictor_id)) / "manifest.json").is_file():
            raise HTTPException(status_code=404, detail=f"predictor '{params.predictor_id}' no existe")

    if run_status_exists(run_id, TASK_INFERENCE):
        run_log.warning("Duplicate run_id rejected: %s", run_id)
        raise HTTPException(status_code=409, detail=f"run_id '{run_id}' already exists for task {TASK_INFERENCE}")

    run_status_insert(run_id, TASK_INFERENCE, STATUS_RUNNING)
    inference_insert_job(run_id, STATUS_RUNNING, None)

    worker_params = params.dict()
    worker_params["run_id"] = run_id
    threading.Thread(
        target=_run_inference_pipeline_worker,
        args=(run_id, worker_params),
        daemon=True,
    ).start()

    run_log.info("POST /run/inference accepted run_id=%s", run_id)
    return {"status": "accepted", "run_id": run_id, "log_file": str(get_log_path(run_id))}


def _read_mpnn_progress(run_id: str):
    """Child writes outputs/{run_name}/progress.json. Minibatch jobs set run_name = run_id."""
    path = OUTPUTS / run_id / "progress.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@app.get("/run/mpnn/status/{run_id}")
def mpnn_status(run_id: str):
    """Get MPNN+RF_DIFFUSION run status by run_id. When COMPLETED, returns summary (params, fasta, best PDB) and pagination info (total_records, total_batches, batch_size). Use GET /run/mpnn/status/{run_id}/detail?batch=N to fetch detail batches. When RUNNING or ERROR, returns status row only."""
    logger.info("GET /run/mpnn/status/%s", run_id)
    row = run_status_get(run_id, TASK_MPNN_RF_DIFFUSION)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No run found for run_id '{run_id}'")
    if row.get("status") != STATUS_COMPLETED:
        body = {**row, "log_file": str(get_log_path(run_id))}
        if row.get("status") == STATUS_RUNNING:
            progress = _read_mpnn_progress(run_id)
            if progress is not None:
                body["progress"] = progress
        return body
    summary = mpnn_summary_get(run_id)
    total_records = mpnn_detail_count(run_id)
    total_batches = (total_records + BATCH_SIZE_MPNN - 1) // BATCH_SIZE_MPNN if total_records else 0
    return {
        **row,
        "summary": summary or {},
        "log_file": str(get_log_path(run_id)),
        "pagination": {
            "total_records": total_records,
            "total_batches": total_batches,
            "batch_size": BATCH_SIZE_MPNN,
        },
    }


@app.get("/run/inference/status/{run_id}")
def inference_status(run_id: str):
    """Get inference job status by run_id."""
    logger.info("GET /run/inference/status/%s", run_id)
    row = run_status_get(run_id, TASK_INFERENCE)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No inference run found for run_id '{run_id}'")
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT status, error_details, created_at, completed_at,
                   predictor_id, filter_mode, keep_frac, candidates_total,
                   candidates_selected, alphafold_runs
            FROM inference_jobs WHERE run_id = ?
            """,
            (run_id,),
        )
        job = cur.fetchone()
        cur2 = conn.execute("SELECT COUNT(*) FROM inference_jobs_records WHERE run_id = ?", (run_id,))
        total_records = cur2.fetchone()[0]
    job_info = dict(job) if job else {}
    body = {
        **row,
        "job": job_info,
        "total_records": total_records,
        "log_file": str(get_log_path(run_id)),
    }
    if job_info.get("predictor_id"):
        total = job_info.get("candidates_total") or 0
        selected = job_info.get("candidates_selected") or 0
        body["predictor_id"] = job_info.get("predictor_id")
        body["candidates_total"] = total
        body["candidates_selected"] = selected
        body["alphafold_runs"] = job_info.get("alphafold_runs")
        body["alphafold_savings"] = (1.0 - (selected / total)) if total else None
    return body


@app.get("/run/inference/status/{run_id}/detail")
def inference_status_detail(
    run_id: str,
    batch: int = Query(0, ge=0, description="Batch index (0-based). Returns up to 50 detail rows per batch."),
    batch_size: int = Query(50, ge=1, le=500),
):
    """Fetch paginated detail records for an inference job."""
    logger.info("GET /run/inference/status/%s/detail batch=%d batch_size=%d", run_id, batch, batch_size)
    row = run_status_get(run_id, TASK_INFERENCE)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No inference run found for run_id '{run_id}'")

    path = get_run_status_db_path()
    offset = batch * batch_size
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        cur = conn.execute(
            """
            SELECT id, run_id, n, seq, mpnn, plddt, ptm, i_ptm, pae, i_pae, rmsd, status,
                   pred_ptm, pred_i_ptm, filter_score, selected, is_validation, created_at, updated_at
            FROM inference_jobs_records
            WHERE run_id = ?
            ORDER BY n
            LIMIT ? OFFSET ?
            """,
            (run_id, batch_size, offset),
        )
        records = [dict(r) for r in cur.fetchall()]
        cur2 = conn.execute("SELECT COUNT(*) FROM inference_jobs_records WHERE run_id = ?", (run_id,))
        total_records = cur2.fetchone()[0]

    total_batches = (total_records + batch_size - 1) // batch_size if total_records else 0
    return {
        "run_id": run_id,
        "pagination": {
            "total_records": total_records,
            "total_batches": total_batches,
            "batch_size": batch_size,
        },
        "batch_number": batch,
        "detail": records,
    }


@app.get("/run/mpnn/status/{run_id}/detail")
def mpnn_status_detail(
    run_id: str,
    batch: int = Query(0, ge=0, description="Batch index (0-based). Returns up to 50 detail rows per batch."),
):
    """Fetch one batch of detail records (sequences, metrics, PDB content) for a completed MPNN run. Returns 404 if run not found or not COMPLETED."""
    logger.info("GET /run/mpnn/status/%s/detail batch=%d", run_id, batch)
    row = run_status_get(run_id, TASK_MPNN_RF_DIFFUSION)
    if row is None:
        raise HTTPException(status_code=404, detail=f"No run found for run_id '{run_id}'")
    if row.get("status") != STATUS_COMPLETED:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' is not completed (status: {row.get('status')})")
    total_records = mpnn_detail_count(run_id)
    total_batches = (total_records + BATCH_SIZE_MPNN - 1) // BATCH_SIZE_MPNN if total_records else 0
    batch_number = min(batch, max(0, total_batches - 1)) if total_batches else 0
    detail = mpnn_detail_get_batch(run_id, batch_number, BATCH_SIZE_MPNN) if total_records else []
    return {
        "run_id": run_id,
        "pagination": {
            "total_records": total_records,
            "total_batches": total_batches,
            "batch_size": BATCH_SIZE_MPNN,
        },
        "batch_number": batch_number,
        "detail": detail,
    }


_PREDICTOR_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


def _predictor_id_or_400(predictor_id: str) -> str:
    if not _PREDICTOR_ID_RE.fullmatch(predictor_id or ""):
        raise HTTPException(
            status_code=400,
            detail=f"predictor_id inválido (se espera ^[A-Za-z0-9_-]{{1,128}}$): {predictor_id!r}",
        )
    return predictor_id


def _insert_predictor_job(run_id: str, predictor_id: str, params: TrainPredictorParams) -> None:
    now = datetime.now(timezone.utc).isoformat()
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.execute(
            """
            INSERT INTO predictor_jobs (
                run_id, predictor_id, status, task, kind, targets, top_frac, budget_frac,
                min_rec_at_10, cv_folds, seed, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                predictor_id,
                STATUS_RUNNING,
                TASK_PREDICTOR_TRAIN,
                params.kind,
                json.dumps(params.targets),
                params.top_frac,
                params.budget_frac,
                params.min_rec_at_10,
                params.cv_folds,
                params.seed,
                now,
            ),
        )
        conn.commit()


@app.post("/train/predictor")
def train_predictor(params: TrainPredictorParams):
    """Encola el entrenamiento de un predictor. Siempre asíncrono: el POST no entrena."""
    if not params.run_id or not str(params.run_id).strip():
        raise HTTPException(status_code=400, detail="run_id es obligatorio")
    if len(params.records) < 50:
        raise HTTPException(status_code=400, detail="records debe tener al menos 50 filas")
    run_id = str(params.run_id).strip()
    predictor_id = _predictor_id_or_400((params.predictor_id or f"{run_id}_pred").strip())
    LOGS.mkdir(parents=True, exist_ok=True)
    run_log = get_logger(run_id, "api.py")
    run_log.info("POST /train/predictor started predictor_id=%s kind=%s rows=%d", predictor_id, params.kind, len(params.records))

    if run_status_exists(run_id, TASK_PREDICTOR_TRAIN):
        raise HTTPException(status_code=409, detail=f"run_id '{run_id}' already exists for task {TASK_PREDICTOR_TRAIN}")

    from predictor.store import predictor_dir

    manifest = Path(predictor_dir(predictor_id)) / "manifest.json"
    if manifest.is_file() and not params.overwrite:
        raise HTTPException(status_code=409, detail=f"predictor_id '{predictor_id}' ya existe; overwrite=false")

    run_status_insert(run_id, TASK_PREDICTOR_TRAIN, STATUS_RUNNING)
    _insert_predictor_job(run_id, predictor_id, params)

    payload = params.model_dump() if hasattr(params, "model_dump") else params.dict()
    payload["run_id"] = run_id
    payload["predictor_id"] = predictor_id
    params_path = OUTPUTS / f"{run_id}_train.json"
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    params_path.write_text(json.dumps(payload), encoding="utf-8")

    if not SCRIPT_TRAIN_PREDICTOR.exists():
        run_status_update(run_id, TASK_PREDICTOR_TRAIN, STATUS_ERROR, error_details="Script not found")
        raise HTTPException(status_code=500, detail=f"Script not found: {SCRIPT_TRAIN_PREDICTOR}")
    cmd = [
        "python3",
        str(SCRIPT_TRAIN_PREDICTOR),
        "--run_status_db",
        str(get_run_status_db_path()),
        "--params_json",
        str(params_path),
        "--run_id",
        run_id,
    ]
    run_log.info("Launching subprocess: %s", " ".join(cmd))
    try:
        proc = subprocess.Popen(cmd, cwd=str(WORKSPACE), env=run_env_for_child(run_id))
        run_status_set_worker_pid(run_id, TASK_PREDICTOR_TRAIN, proc.pid)
        with sqlite3.connect(str(get_run_status_db_path())) as conn:
            conn.execute(
                "UPDATE predictor_jobs SET worker_pid = ? WHERE run_id = ?",
                (proc.pid, run_id),
            )
            conn.commit()
    except Exception:
        run_log.exception("Failed to launch predictor training")
        run_status_update(run_id, TASK_PREDICTOR_TRAIN, STATUS_ERROR, error_details="Failed to launch worker")
        raise
    return JSONResponse(
        status_code=202,
        content={
            "status": "accepted",
            "run_id": run_id,
            "predictor_id": predictor_id,
            "log_file": str(get_log_path(run_id)),
        },
    )


def _cv_metrics(rows: list[dict]) -> dict:
    """Promedio y desviación estándar de las métricas de CV, por target."""
    import statistics

    grouped: dict[str, dict[str, list[float]]] = {}
    for row in rows:
        bucket = grouped.setdefault(row["target"], {"r2": [], "mae": [], "spearman": [], "rec_at_b": []})
        for key in bucket:
            value = row.get(key)
            if value is not None:
                bucket[key].append(float(value))
    summary = {}
    for target, bucket in grouped.items():
        summary[target] = {}
        for key, values in bucket.items():
            if not values:
                summary[target][key] = None
                summary[target][f"{key}_sd"] = None
                continue
            summary[target][key] = sum(values) / len(values)
            summary[target][f"{key}_sd"] = statistics.pstdev(values) if len(values) > 1 else 0.0
    return summary


@app.get("/train/predictor/status/{run_id}")
def train_predictor_status(run_id: str):
    """Fila de predictor_jobs. Si COMPLETED, incluye métricas de CV, manifest y folds."""
    path = get_run_status_db_path()
    with sqlite3.connect(str(path)) as conn:
        conn.row_factory = sqlite3.Row
        job = conn.execute("SELECT * FROM predictor_jobs WHERE run_id = ?", (run_id,)).fetchone()
        if job is None:
            raise HTTPException(status_code=404, detail=f"No predictor job for run_id '{run_id}'")
        cv_rows = [
            dict(row)
            for row in conn.execute(
                "SELECT fold, target, model_id, r2, mae, spearman, rec_at_b FROM predictor_job_cv WHERE run_id = ? ORDER BY fold, target",
                (run_id,),
            ).fetchall()
        ]
    body = dict(job)
    body["log_file"] = str(get_log_path(run_id))
    if body.get("status") == STATUS_COMPLETED:
        body["metrics"] = _cv_metrics(cv_rows)
        body["cv"] = cv_rows
        try:
            from predictor.store import predictor_dir

            manifest_path = Path(predictor_dir(body["predictor_id"])) / "manifest.json"
            body["manifest"] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else None
        except Exception:
            body["manifest"] = None
    return body


@app.get("/predictors")
def list_predictors_endpoint():
    from predictor.store import list_predictors

    return {"predictors": list_predictors()}


def _predictor_manifest(predictor_id: str) -> dict:
    from predictor.store import predictor_dir

    _predictor_id_or_400(predictor_id)
    manifest_path = Path(predictor_dir(predictor_id)) / "manifest.json"
    if not manifest_path.is_file():
        raise HTTPException(status_code=404, detail=f"predictor '{predictor_id}' no existe")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _metrics_available(manifest: dict) -> bool:
    metrics = manifest.get("metrics") if isinstance(manifest.get("metrics"), dict) else {}
    return bool(metrics.get("metrics_available"))


@app.get("/predictors/{predictor_id}")
def get_predictor_endpoint(predictor_id: str):
    return _predictor_manifest(predictor_id)


@app.get("/predictors/{predictor_id}/metrics")
def predictor_metrics_endpoint(predictor_id: str):
    """Métricas OOF del manifest. Un predictor viejo responde metrics_available=false."""
    manifest = _predictor_manifest(predictor_id)
    if not _metrics_available(manifest):
        return {"predictor_id": predictor_id, "metrics_available": False}
    metrics = dict(manifest.get("metrics") or {})
    metrics["predictor_id"] = predictor_id
    metrics["metrics_available"] = True
    metrics["training_unique"] = manifest.get("training_unique")
    metrics["accepted"] = manifest.get("accepted")
    metrics["selected_model"] = manifest.get("selected_model")
    return metrics


@app.get("/predictors/{predictor_id}/oof")
def predictor_oof_endpoint(predictor_id: str, target: str = "i_ptm", max_points: int = 3000):
    """Muestreo de predicciones OOF. Las métricas se calculan con todos los puntos."""
    from predictor.store import predictor_dir

    _predictor_id_or_400(predictor_id)
    if not _metrics_available(_predictor_manifest(predictor_id)):
        return {"predictor_id": predictor_id, "metrics_available": False, "points": [], "total": 0, "shown": 0}
    oof_path = Path(predictor_dir(predictor_id)) / "oof.json"
    if not oof_path.is_file():
        return {"predictor_id": predictor_id, "metrics_available": False, "points": [], "total": 0, "shown": 0}
    payload = json.loads(oof_path.read_text(encoding="utf-8"))
    bucket = (payload.get("targets") or {}).get(target)
    if not bucket:
        raise HTTPException(status_code=404, detail=f"el predictor no tiene OOF para '{target}'")
    y_true = bucket.get("y_true") or []
    y_pred = bucket.get("y_pred") or []
    seq_ids = payload.get("seq_id") or []
    total = len(y_true)
    limit = max(1, min(int(max_points), 3000))
    indexes = list(range(total))
    if total > limit:
        import numpy as np

        rng = np.random.default_rng(int(payload.get("seed") or 42))
        indexes = sorted(int(value) for value in rng.choice(total, size=limit, replace=False))
    points = [
        {"seq_id": seq_ids[i] if i < len(seq_ids) else None, "y_true": y_true[i], "y_pred": y_pred[i]}
        for i in indexes
    ]
    return {
        "predictor_id": predictor_id,
        "metrics_available": True,
        "target": target,
        "total": total,
        "shown": len(points),
        "metrics": bucket.get("metrics"),
        "points": points,
    }


@app.delete("/predictors/{predictor_id}")
def delete_predictor_endpoint(predictor_id: str):
    from predictor.store import delete_predictor

    _predictor_id_or_400(predictor_id)
    try:
        delete_predictor(predictor_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"status": "deleted", "predictor_id": predictor_id}


@app.get("/predictors/{predictor_id}/export")
def export_predictor_endpoint(predictor_id: str):
    from predictor.store import export_predictor

    _predictor_id_or_400(predictor_id)
    try:
        archive = export_predictor(predictor_id)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return FileResponse(archive, filename=Path(archive).name, media_type="application/gzip")


@app.post("/predictors/import")
def import_predictor_endpoint(file: UploadFile = File(...)):
    from predictor.store import import_predictor

    OUTPUTS.mkdir(parents=True, exist_ok=True)
    dest = OUTPUTS / f"import_{uuid.uuid4().hex}.tar.gz"
    dest.write_bytes(file.file.read())
    try:
        return import_predictor(str(dest))
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/run/rosetta")
def run_rosetta(params: RosettaParams):
    """Run step 3: Rosetta stability analysis on PDBs from {run_name}/ or {run_name}_0.pdb"""
    run_id = resolve_run_id(params.run_id)
    LOGS.mkdir(parents=True, exist_ok=True)
    run_log = get_logger(run_id, "api.py")
    run_log.info("POST /run/rosetta started")
    run_log.info("Request parameters: %s", params.dict())
    args = ["--run_id", run_id, "--run_name", params.run_name]
    code, out, err = run_script(SCRIPT_ROSETTA, args, run_id=run_id)
    if code != 0:
        run_log.error("POST /run/rosetta FAILED returncode=%d", code)
        raise HTTPException(status_code=500, detail={"returncode": code, "stdout": out, "stderr": err})
    run_log.info("POST /run/rosetta completed successfully")
    return {
        "status": "ok",
        "run_id": run_id,
        "run_name": params.run_name,
        "log_file": str(get_log_path(run_id)),
        "stdout": out,
        "stderr": err,
    }


@app.post("/run/pipeline")
def run_pipeline(params: PipelineParams):
    """Run all three steps in sequence with a single run_name."""
    logger.info("POST /run/pipeline payload=%s", params.dict())
    run_name = params.run_name
    timeout = params.timeout_per_step
    pipeline_run_id = uuid.uuid4().hex
    LOGS.mkdir(parents=True, exist_ok=True)
    pipeline_log = get_logger(pipeline_run_id, "api.py")
    pipeline_log.info("POST /run/pipeline started run_name=%s pipeline_run_id=%s", run_name, pipeline_run_id)
    results = {}

    # Step 1
    code1, out1, err1 = run_script(
        SCRIPT_RFDIFFUSION,
        [
            "--run_id", pipeline_run_id,
            "--run_name", run_name,
            "--contigs", params.contigs_rfdiffusion,
            "--pdb", params.pdb,
            "--iterations", str(params.iterations),
            "--num_designs", str(params.num_designs),
            "--hotspot", params.hotspot,
            "--chain_to_remove", params.chain_to_remove or "",
        ],
        timeout=timeout,
        run_id=pipeline_run_id,
    )
    results["rfdiffusion"] = {"returncode": code1, "stdout": out1, "stderr": err1}
    if code1 != 0:
        logger.info("POST /run/pipeline step=rfdiffusion FAILED returncode=%d stderr=%s", code1, err1)
        raise HTTPException(status_code=500, detail={"step": "rfdiffusion", "results": results})

    # Step 2
    mpnn_args = [
        "--run_id", pipeline_run_id,
        "--run_name", run_name,
        "--contigs", params.contigs_mpnn,
        "--num_seqs", str(params.num_seqs),
        "--num_designs", str(params.num_designs),
    ]
    if params.use_alphafold:
        mpnn_args.append("--use_alphafold")
    code2, out2, err2 = run_script(SCRIPT_MPNN, mpnn_args, timeout=timeout, run_id=pipeline_run_id)
    results["mpnn"] = {"returncode": code2, "stdout": out2, "stderr": err2}
    if code2 != 0:
        logger.info("POST /run/pipeline step=mpnn FAILED returncode=%d stderr=%s", code2, err2)
        raise HTTPException(status_code=500, detail={"step": "mpnn", "results": results})

    # Step 3
    code3, out3, err3 = run_script(
        SCRIPT_ROSETTA,
        ["--run_id", pipeline_run_id, "--run_name", run_name],
        timeout=timeout,
        run_id=pipeline_run_id,
    )
    results["rosetta"] = {"returncode": code3, "stdout": out3, "stderr": err3}
    if code3 != 0:
        logger.info("POST /run/pipeline step=rosetta FAILED returncode=%d stderr=%s", code3, err3)
        raise HTTPException(status_code=500, detail={"step": "rosetta", "results": results})

    pipeline_log.info("POST /run/pipeline completed successfully run_name=%s", run_name)
    return {
        "status": "ok",
        "run_name": run_name,
        "pipeline_run_id": pipeline_run_id,
        "log_file": str(get_log_path(pipeline_run_id)),
        "results": results,
    }
