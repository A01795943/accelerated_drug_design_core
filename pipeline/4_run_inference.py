import argparse
import contextlib
import io
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np

warnings.filterwarnings("ignore")

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from common.logger import get_logger, resolve_run_id

base_path = _REPO_ROOT
PROCESS_NAME = "4_run_inference.py"

MODEL = None
EMBEDDER = None
DEVICE = None


def load_resources(logger=None):
    """Load model and embedder once."""
    global MODEL, EMBEDDER, DEVICE
    import torch
    from esm2_embedder import ESM2Embedder

    if DEVICE is None:
        DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if MODEL is None:
        model_path = os.path.join(base_path, "api", "model.pkl")
        if logger:
            logger.info("Loading model from %s", model_path)
        MODEL = joblib.load(model_path)

    if EMBEDDER is None:
        if logger:
            logger.info("Loading ESM2 embedder on device=%s", DEVICE)
        with contextlib.redirect_stdout(io.StringIO()):
            EMBEDDER = ESM2Embedder(device=DEVICE, batch_size=1)


def run_inference(sequence: str, energy_score: float, logger=None) -> dict:
    """Return ptm and iptm predictions."""
    clean_sequence = sequence.replace("/", "")
    if logger:
        logger.info("Inference started seq_len=%d energy_score=%s", len(clean_sequence), energy_score)

    try:
        load_resources(logger)

        with contextlib.redirect_stdout(io.StringIO()):
            embeddings = EMBEDDER.embed([clean_sequence])
            if hasattr(embeddings, "numpy"):
                X_emb = embeddings.numpy()
            else:
                X_emb = np.asarray(embeddings)

        X_final = np.hstack([X_emb, [[float(energy_score)]]])
        preds = MODEL.predict(X_final)
        result = {
            "ptm": round(float(preds[0][0]), 4),
            "iptm": round(float(preds[0][1]), 4),
        }
        if logger:
            logger.info("Inference result: %s", result)
        return result
    except Exception as exc:
        if logger:
            logger.exception("Inference failed: %s", exc)
        return {"ptm": None, "iptm": None, "error": str(exc)}


def main():
    parser = argparse.ArgumentParser(description="Step 4: surrogate ptm/iptm inference")
    parser.add_argument("--run_id", "--run-id", dest="run_id", type=str, default=None)
    parser.add_argument("sequence", nargs="?", default=None)
    parser.add_argument("energy_score", nargs="?", default=None)
    args = parser.parse_args()

    run_id = resolve_run_id(args.run_id)
    run_logger = get_logger(run_id, PROCESS_NAME)
    run_logger.info("%s started", PROCESS_NAME)

    if args.sequence is None or args.energy_score is None:
        run_logger.error("Usage: python3 4_run_inference.py [--run_id ID] <sequence> <score>")
        sys.exit(1)

    run_logger.info("CLI arguments: sequence_len=%d energy_score=%s", len(args.sequence), args.energy_score)
    t0 = time.time()
    result = run_inference(args.sequence, float(args.energy_score), logger=run_logger)
    run_logger.info("Finished in %.2f seconds", time.time() - t0)
    print(json.dumps(result))
    sys.exit(0 if result.get("error") is None else 1)


def apply_predictor_filter(
    seqs: list[str],
    mpnn: np.ndarray,
    temperature: np.ndarray,
    predictor,
    seq_len: int,
    feature_spec_version: str,
    filter_mode: str,
    keep_frac: float | None,
    keep_min: int | None,
    score_threshold: float | None,
) -> list[dict]:
    """Puntúa candidatos con el predictor entrenado. No degrada si la spec o la longitud no coinciden."""
    if filter_mode == "none":
        return [
            {"pred_ptm": None, "pred_i_ptm": None, "filter_score": None, "selected": 1}
            for _ in seqs
        ]
    from predictor.featurizer import build_features_for_inference

    bundle = build_features_for_inference(seqs, mpnn, temperature, seq_len, feature_spec_version)
    if bundle.excluded_indices:
        raise ValueError(
            "longitud de binder distinta a la del predictor "
            f"(seq_len={seq_len}, indices excluidos={bundle.excluded_indices}); no se degrada a sin filtro"
        )
    preds = predictor.predict(bundle)
    scores = predictor.score(bundle)
    mask = select_indices(scores, filter_mode, keep_frac, keep_min, score_threshold)
    rows = []
    for index, selected in enumerate(mask.tolist()):
        rows.append(
            {
                "pred_ptm": None if "ptm" not in preds else float(preds["ptm"][index]),
                "pred_i_ptm": None if "i_ptm" not in preds else float(preds["i_ptm"][index]),
                "filter_score": float(scores[index]),
                "selected": 1 if selected else 0,
            }
        )
    return rows


def select_indices(
    scores: np.ndarray,
    filter_mode: str,
    keep_frac: float | None,
    keep_min: int | None,
    score_threshold: float | None,
) -> np.ndarray:
    """Máscara booleana de candidatos que pasan el filtro. Respeta keep_min."""
    scores = np.asarray(scores, dtype=np.float64)
    n = int(scores.shape[0])
    floor = max(0, int(keep_min or 0))
    if filter_mode == "none" or n == 0:
        return np.ones(n, dtype=bool)
    if filter_mode == "threshold":
        if score_threshold is None:
            raise ValueError("filter_mode=threshold requiere score_threshold")
        chosen = scores >= float(score_threshold)
        if int(chosen.sum()) < floor:
            chosen = np.zeros(n, dtype=bool)
            chosen[np.argsort(-scores, kind="mergesort")[: min(floor, n)]] = True
        return chosen
    if filter_mode != "top_frac":
        raise ValueError(f"filter_mode desconocido: {filter_mode}")
    if keep_frac is None:
        raise ValueError("filter_mode=top_frac requiere keep_frac")
    k = max(int(round(float(keep_frac) * n)), floor)
    k = min(max(k, 0), n)
    chosen = np.zeros(n, dtype=bool)
    if k:
        chosen[np.argsort(-scores, kind="mergesort")[:k]] = True
    return chosen


def apply_validation_holdout(rows: list[dict], validation_frac: float | None, seed_key: str) -> int:
    """Marca una fracción del conjunto completo, tomada de las no seleccionadas, como holdout.

    Esas filas quedan selected=1 e is_validation=1 para que igual pasen a AlphaFold.
    validation_frac None o 0 no marca ninguna. Si hay menos rechazadas que el cupo, marca las que hay.
    El RNG sale de seed_key (el run_id) para que el mismo job repita la misma muestra.
    """
    for row in rows:
        row["is_validation"] = 0
    if validation_frac is None or float(validation_frac) <= 0 or not rows:
        return 0
    k = int(round(float(validation_frac) * len(rows)))
    if k <= 0:
        return 0
    rejects = [index for index, row in enumerate(rows) if not row.get("selected")]
    rng = random.Random(seed_key)
    rng.shuffle(rejects)
    marked = 0
    for index in rejects[:k]:
        rows[index]["selected"] = 1
        rows[index]["is_validation"] = 1
        marked += 1
    return marked


if __name__ == "__main__":
    main()
