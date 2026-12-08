"""Featurización portada del notebook Backbone17_Experimentos_Mejora (celda de features).

El orden de columnas es el de XGBoost en ese notebook: one-hot | aux (mpnn, temperature) | physchem.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_IDX = {aa: i for i, aa in enumerate(AA)}

# Hidropatía Kyte-Doolittle y volumen de Zamyatnin, en el orden del notebook.
_KD = dict(
    A=1.8, C=2.5, D=-3.5, E=-3.5, F=2.8, G=-0.4, H=-3.2, I=4.5, K=-3.9, L=3.8,
    M=1.9, N=-3.5, P=-1.6, Q=-3.5, R=-4.5, S=-0.8, T=-0.7, V=4.2, W=-0.9, Y=-1.3,
)
_VOL = dict(
    A=88.6, C=108.5, D=111.1, E=138.4, F=189.9, G=60.1, H=153.2, I=166.7, K=168.6, L=166.7,
    M=162.9, N=114.1, P=112.7, Q=143.8, R=173.4, S=89.0, T=116.1, V=140.0, W=227.8, Y=193.6,
)
_CHG = {aa: 0.0 for aa in AA}
_CHG.update(D=-1.0, E=-1.0, K=1.0, R=1.0, H=0.1)

# Columnas: KD, VOL, CHG, aromático (F/W/Y), es Gly, es Pro.
PROP_TABLE = np.array(
    [[_KD[aa], _VOL[aa], _CHG[aa], float(aa in "FWY"), float(aa == "G"), float(aa == "P")] for aa in AA],
    dtype=np.float32,
)
PROP_NAMES = ("kd", "vol", "chg", "aromatic", "gly", "pro")

FEATURE_SPEC_VERSION = "v1"
NUMERIC_DEDUP_COLUMNS = ("ptm", "i_ptm", "pae", "i_pae", "plddt", "rmsd", "mpnn", "temperature")


def split_binder(seq: str) -> str:
    """Devuelve el binder de una secuencia 'target/binder'. Sin '/', lanza ValueError."""
    if seq is None or "/" not in seq:
        raise ValueError(f"la secuencia no tiene formato target/binder: {seq!r}")
    binder = seq.split("/", 1)[1]
    if not binder:
        raise ValueError(f"el binder está vacío en {seq!r}")
    return binder


def dedup_by_binder(records: list[dict]) -> pd.DataFrame:
    """Agrupa por binder y promedia las métricas numéricas.

    En el dataset de experimentos hay ~2.8 copias idénticas por secuencia. Si se
    parte por fila, la misma secuencia cae en entrenamiento y en prueba y el R²
    queda inflado. Aquí cada binder aporta una sola fila (media de ptm, i_ptm,
    pae, i_pae, plddt, rmsd, mpnn y temperature). El resultado se ordena por binder.
    """
    rows = []
    for record in records:
        binder = split_binder(str(record.get("seq", "")))
        row = {"binder": binder}
        for column in NUMERIC_DEDUP_COLUMNS:
            value = record.get(column)
            row[column] = float(value) if value is not None and value != "" else np.nan
        rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        return pd.DataFrame(columns=["binder", *NUMERIC_DEDUP_COLUMNS])
    grouped = (
        frame.groupby("binder", as_index=False)[list(NUMERIC_DEDUP_COLUMNS)]
        .mean()
        .sort_values("binder")
        .reset_index(drop=True)
    )
    return grouped


@dataclass
class FeatureBundle:
    """Matriz de features con nombres de columna estables para H2O y FLAML."""

    X: np.ndarray
    seq_len: int
    feature_spec_version: str
    column_names: list[str]
    excluded_indices: list[int] | None = None

    def as_dataframe(self) -> pd.DataFrame:
        """DataFrame con los nombres de columna del bundle."""
        return pd.DataFrame(self.X, columns=self.column_names)


def column_names_for(seq_len: int) -> list[str]:
    """Nombres estables: oh_p{pos}_{AA}, mpnn, temperature, pc_p{pos}_{prop}."""
    names: list[str] = []
    for pos in range(seq_len):
        for aa in AA:
            names.append(f"oh_p{pos}_{aa}")
    names.extend(["mpnn", "temperature"])
    for pos in range(seq_len):
        for prop in PROP_NAMES:
            names.append(f"pc_p{pos}_{prop}")
    return names


def build_features(df: pd.DataFrame, seq_len: int | None = None) -> tuple[FeatureBundle, list[int]]:
    """One-hot + [mpnn, temperature] + physchem por posición, en ese orden.

    Si seq_len es None, se infiere del máximo y todas las secuencias deben medir
    lo mismo: el predictor es por backbone y asume longitud fija.
    Si se pasa seq_len (inferencia), las filas que no miden eso se excluyen y
    se devuelve su índice posicional original.
    """
    if "binder" not in df.columns:
        raise ValueError("build_features espera una columna 'binder'")
    binders = [str(value) for value in df["binder"].tolist()]
    lengths = [len(seq) for seq in binders]
    excluded: list[int] = []
    if seq_len is None:
        if not lengths:
            raise ValueError("no hay binders para featurizar")
        seq_len = max(lengths)
        if any(length != seq_len for length in lengths):
            raise AssertionError(
                "el predictor es por backbone y asume longitud fija; "
                f"se encontraron longitudes {sorted(set(lengths))}"
            )
        keep = list(range(len(binders)))
    else:
        keep = [i for i, length in enumerate(lengths) if length == seq_len]
        excluded = [i for i, length in enumerate(lengths) if length != seq_len]

    kept = [binders[i] for i in keep]
    _validate_alphabet(kept)
    idx = np.array([[AA_IDX[char] for char in seq] for seq in kept], dtype=np.int64) if kept else np.zeros((0, seq_len), dtype=np.int64)
    one_hot = _onehot_flat(idx, seq_len)
    aux = _aux_matrix(df, keep)
    phys = PROP_TABLE[idx].reshape(len(kept), -1).astype(np.float32) if kept else np.zeros((0, seq_len * 6), dtype=np.float32)
    matrix = np.hstack([one_hot, aux, phys]).astype(np.float32)
    bundle = FeatureBundle(
        X=matrix,
        seq_len=seq_len,
        feature_spec_version=FEATURE_SPEC_VERSION,
        column_names=column_names_for(seq_len),
        excluded_indices=excluded,
    )
    return bundle, excluded


def build_features_for_inference(
    seqs: list[str],
    mpnn: np.ndarray,
    temperature: np.ndarray,
    seq_len: int,
    feature_spec_version: str,
) -> FeatureBundle:
    """Features de inferencia. Falla si feature_spec_version no es la vigente."""
    if feature_spec_version != FEATURE_SPEC_VERSION:
        raise ValueError(
            f"feature_spec_version incompatible: modelo={feature_spec_version!r} "
            f"código={FEATURE_SPEC_VERSION!r}"
        )
    frame = pd.DataFrame(
        {
            "binder": [split_binder(seq) for seq in seqs],
            "mpnn": np.asarray(mpnn, dtype=np.float32),
            "temperature": np.asarray(temperature, dtype=np.float32),
        }
    )
    bundle, _excluded = build_features(frame, seq_len=seq_len)
    return bundle


def _validate_alphabet(seqs: list[str]) -> None:
    bad = [seq for seq in seqs if any(char not in AA_IDX for char in seq)]
    if bad:
        raise ValueError(f"{len(bad)} secuencia(s) inválida(s); ejemplo: {bad[0]!r}")


def _onehot_flat(idx: np.ndarray, seq_len: int) -> np.ndarray:
    """Misma indexación que onehot_flat del notebook: columna p*20 + índice de AA."""
    matrix = np.zeros((len(idx), seq_len * 20), dtype=np.float32)
    if len(idx) == 0:
        return matrix
    matrix[np.arange(len(idx))[:, None], np.arange(seq_len)[None, :] * 20 + idx] = 1.0
    return matrix


def _aux_matrix(df: pd.DataFrame, keep: list[int]) -> np.ndarray:
    mpnn = pd.to_numeric(df["mpnn"], errors="coerce").to_numpy(dtype=np.float64) if "mpnn" in df.columns else np.zeros(len(df))
    temperature = (
        pd.to_numeric(df["temperature"], errors="coerce").to_numpy(dtype=np.float64)
        if "temperature" in df.columns
        else np.zeros(len(df))
    )
    if not keep:
        return np.zeros((0, 2), dtype=np.float32)
    stacked = np.column_stack([mpnn[keep], temperature[keep]]).astype(np.float32)
    stacked = np.nan_to_num(stacked, nan=0.0)
    return stacked
