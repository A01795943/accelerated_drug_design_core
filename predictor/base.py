"""Contrato público de un predictor de secuencias por backbone."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from predictor.featurizer import FeatureBundle


@dataclass
class PredictorMetadata:
    """Metadatos serializables de un predictor entrenado."""

    predictor_id: str
    kind: str
    created_at: str
    seq_len: int
    targets: list[str]
    feature_spec_version: str
    training_rows: int
    training_unique: int
    temperatures: list[float]
    metrics: dict
    selected_model: str
    accepted: bool
    min_rec_at_10: float
    library_versions: dict = field(default_factory=dict)


class SequencePredictor(ABC):
    """Interfaz mínima para acoplar y desacoplar un motor de AutoML."""

    kind: ClassVar[str]

    @abstractmethod
    def fit(self, features: FeatureBundle, labels: dict[str, np.ndarray], config: dict) -> None:
        """Entrena un modelo por target sobre el FeatureBundle."""

    @abstractmethod
    def predict(self, features: FeatureBundle) -> dict[str, np.ndarray]:
        """Devuelve una predicción por target, alineada con las filas de features."""

    @abstractmethod
    def save(self, dir_path: str) -> None:
        """Escribe los artefactos del modelo dentro de dir_path."""

    @classmethod
    @abstractmethod
    def load(cls, dir_path: str) -> "SequencePredictor":
        """Reconstruye el predictor desde los artefactos de dir_path."""

    @abstractmethod
    def metadata(self) -> PredictorMetadata:
        """Metadatos que el driver conoce tras fit o load."""

    def score(self, features: FeatureBundle) -> np.ndarray:
        """Score único de filtrado: promedio de rangos normalizados de ptm e i_ptm.

        Cada predicción se convierte a rango en [0, 1] (1 = mejor valor predicho).
        Si solo hay un target, se devuelve el rango de ese target.
        """
        preds = self.predict(features)
        if not preds:
            raise ValueError("el predictor no devolvió ningún target")
        ordered = [preds[name] for name in ("ptm", "i_ptm") if name in preds]
        if not ordered:
            ordered = [next(iter(preds.values()))]
        ranks = [_rank01(np.asarray(values, dtype=np.float64)) for values in ordered]
        if len(ranks) == 1:
            return ranks[0]
        return np.mean(np.stack(ranks, axis=0), axis=0).astype(np.float64)


def _rank01(values: np.ndarray) -> np.ndarray:
    """Rango promedio normalizado a [0, 1]. El mayor valor queda en 1."""
    n = int(values.shape[0])
    if n == 0:
        return np.asarray(values, dtype=np.float64)
    if n == 1:
        return np.ones(1, dtype=np.float64)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    # Empates: rango promedio, igual que scipy.stats.rankdata(method="average").
    i = 0
    while i < n:
        j = i + 1
        while j < n and values[order[j]] == values[order[i]]:
            j += 1
        # ranks 1-based promedio del bloque
        avg = (i + 1 + j) / 2.0
        ranks[order[i:j]] = avg
        i = j
    return (ranks - 1.0) / (n - 1.0)
