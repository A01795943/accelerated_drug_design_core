"""Métricas de regresión y de selección del mejor modelo (rec@10%)."""
from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr


def r2(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Coeficiente de determinación. 0.0 si la varianza real es nula."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    ss_tot = float(np.sum((truth - truth.mean()) ** 2))
    if ss_tot == 0.0:
        return 0.0
    ss_res = float(np.sum((truth - pred) ** 2))
    return 1.0 - ss_res / ss_tot


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Error absoluto medio."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.size == 0:
        return 0.0
    return float(np.mean(np.abs(truth - pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Raíz del error cuadrático medio."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.size == 0:
        return 0.0
    return float(np.sqrt(np.mean((truth - pred) ** 2)))


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Correlación de Spearman. 0.0 si no está definida."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.size < 2:
        return 0.0
    coef = spearmanr(truth, pred).correlation
    if coef is None or np.isnan(coef):
        return 0.0
    return float(coef)


def p_at_k(y_true: np.ndarray, y_pred: np.ndarray, k: int) -> float:
    """De los k mejores predichos, qué fracción está entre los k mejores reales."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    n = int(truth.shape[0])
    if k <= 0 or n == 0:
        return 0.0
    k = min(k, n)
    true_top = set(np.argsort(-truth, kind="mergesort")[:k].tolist())
    pred_top = np.argsort(-pred, kind="mergesort")[:k]
    hits = sum(1 for index in pred_top if int(index) in true_top)
    return hits / k


def rec_at_b(y_true: np.ndarray, y_pred: np.ndarray, top_frac: float, budget_frac: float) -> float:
    """De los K mejores reales, qué fracción cae en el presupuesto mejor predicho.

    K = round(top_frac * n) y el presupuesto es round(budget_frac * n).
    Con top_frac=0.10 y budget_frac=0.10 es el rec@10% que elige el modelo.
    """
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    n = int(truth.shape[0])
    if n == 0:
        return 0.0
    k = int(round(top_frac * n))
    budget = int(round(budget_frac * n))
    if k <= 0 or budget <= 0:
        return 0.0
    k = min(k, n)
    budget = min(budget, n)
    true_top = set(np.argsort(-truth, kind="mergesort")[:k].tolist())
    pred_top = set(np.argsort(-pred, kind="mergesort")[:budget].tolist())
    return len(true_top & pred_top) / k


def selection_score(
    y_true_by_target: dict[str, np.ndarray],
    y_pred_by_target: dict[str, np.ndarray],
    top_frac: float,
    budget_frac: float,
) -> float:
    """Promedio simple de rec@B% sobre los targets (ptm e i_ptm)."""
    names = [name for name in y_true_by_target if name in y_pred_by_target]
    if not names:
        raise ValueError("no hay targets en común para selection_score")
    scores = [
        rec_at_b(y_true_by_target[name], y_pred_by_target[name], top_frac, budget_frac)
        for name in names
    ]
    return float(np.mean(scores))


def enrichment(precision: float, k: int, n: int) -> float:
    """precision@K dividida por la precisión que daría el azar (K/N)."""
    if k <= 0 or n <= 0 or precision < 0:
        return 0.0
    expected = k / n
    if expected == 0.0:
        return 0.0
    return float(precision / expected)


def bootstrap_ci(stat, y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 1000, seed: int = 42) -> list[float]:
    """Percentiles 2.5 y 97.5 de una métrica re-muestreando filas con reposición."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    n = int(truth.shape[0])
    if n == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    values = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        chosen = rng.integers(0, n, n)
        values[i] = float(stat(truth[chosen], pred[chosen]))
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def target_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_frac: float,
    budget_frac: float,
    seed: int = 42,
    n_boot: int = 1000,
) -> dict:
    """Métricas OOF de un target, con IC 95% de r2 y Spearman."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    n = int(truth.shape[0])
    k = int(round(top_frac * n))
    k = min(max(k, 0), n)
    precision = p_at_k(truth, pred, k)
    return {
        "r2": r2(truth, pred),
        "mae": mae(truth, pred),
        "rmse": rmse(truth, pred),
        "spearman": spearman(truth, pred),
        "precision_at_k": precision,
        "k": k,
        "rec_at_10": rec_at_b(truth, pred, 0.10, 0.10),
        "rec_at_b": rec_at_b(truth, pred, top_frac, budget_frac),
        "enrichment": enrichment(precision, k, n),
        "r2_ci95": bootstrap_ci(r2, truth, pred, n_boot, seed),
        "spearman_ci95": bootstrap_ci(spearman, truth, pred, n_boot, seed),
        "n": n,
    }
