"""Filesystem de predictores bajo PREDICTOR_DIR (default /workspace/predictors)."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import tarfile
from dataclasses import asdict
from pathlib import Path

from predictor.base import PredictorMetadata, SequencePredictor
from predictor.registry import get_predictor_class

_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_CACHE: dict[str, SequencePredictor] = {}


def predictor_root() -> Path:
    """Directorio raíz. PREDICTOR_DIR lo sobreescribe; si no, /workspace/predictors."""
    return Path(os.environ.get("PREDICTOR_DIR", "/workspace/predictors"))


def predictor_dir(predictor_id: str) -> str:
    """Ruta del directorio de un predictor ya validada contra path traversal."""
    return str(predictor_root() / _validate_id(predictor_id))


def save_predictor(predictor: SequencePredictor, metadata: PredictorMetadata) -> str:
    """Escribe manifest.json y los artefactos del modelo. Devuelve el directorio."""
    directory = Path(predictor_dir(metadata.predictor_id))
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True, exist_ok=True)
    predictor.save(str(directory))
    manifest = asdict(metadata)
    index_path = directory / "models_index.json"
    if index_path.is_file():
        manifest["model_files"] = json.loads(index_path.read_text(encoding="utf-8"))
    (directory / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    _CACHE[metadata.predictor_id] = predictor
    return str(directory)


def load_predictor(predictor_id: str) -> SequencePredictor:
    """Carga por kind del manifest y cachea la instancia en memoria."""
    predictor_id = _validate_id(predictor_id)
    cached = _CACHE.get(predictor_id)
    if cached is not None:
        return cached
    directory = Path(predictor_dir(predictor_id))
    manifest = _read_manifest(directory)
    kind = manifest.get("kind")
    if not kind:
        raise FileNotFoundError(f"manifest sin kind para predictor '{predictor_id}'")
    cls = get_predictor_class(str(kind))
    predictor = cls.load(str(directory))
    _CACHE[predictor_id] = predictor
    return predictor


def list_predictors() -> list[dict]:
    """Manifiestos de cada subdirectorio que tenga manifest.json."""
    root = predictor_root()
    if not root.is_dir():
        return []
    manifests = []
    for child in sorted(root.iterdir()):
        manifest_path = child / "manifest.json"
        if child.is_dir() and manifest_path.is_file():
            manifests.append(json.loads(manifest_path.read_text(encoding="utf-8")))
    return manifests


def delete_predictor(predictor_id: str) -> None:
    """Borra el directorio y purga la caché en memoria."""
    predictor_id = _validate_id(predictor_id)
    directory = Path(predictor_dir(predictor_id))
    if not directory.is_dir():
        raise FileNotFoundError(f"predictor '{predictor_id}' no existe")
    shutil.rmtree(directory)
    _CACHE.pop(predictor_id, None)


def export_predictor(predictor_id: str) -> str:
    """Empaqueta el directorio en un .tar.gz junto a la raíz y devuelve esa ruta."""
    predictor_id = _validate_id(predictor_id)
    directory = Path(predictor_dir(predictor_id))
    if not (directory / "manifest.json").is_file():
        raise FileNotFoundError(f"predictor '{predictor_id}' no existe")
    archive = predictor_root() / f"{predictor_id}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(directory, arcname=predictor_id)
    return str(archive)


def import_predictor(tar_path: str) -> dict:
    """Extrae un .tar.gz en la raíz y devuelve el manifest. Rechaza paths fuera del id."""
    root = predictor_root()
    root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        members = tar.getmembers()
        _assert_safe_members(members)
        tar.extractall(root)
    top_names = {Path(member.name).parts[0] for member in members if member.name}
    if len(top_names) != 1:
        raise ValueError("el archivo debe contener un único directorio de predictor")
    predictor_id = _validate_id(next(iter(top_names)))
    manifest = _read_manifest(root / predictor_id)
    _CACHE.pop(predictor_id, None)
    return manifest


def clear_cache() -> None:
    """Vacía la caché en memoria. Útil en pruebas."""
    _CACHE.clear()


def _validate_id(predictor_id: str) -> str:
    if not predictor_id or not _ID_RE.fullmatch(predictor_id):
        raise ValueError(f"predictor_id inválido: {predictor_id!r}")
    return predictor_id


def _read_manifest(directory: Path) -> dict:
    path = directory / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"no hay manifest.json en {directory}")
    return json.loads(path.read_text(encoding="utf-8"))


def _assert_safe_members(members: list[tarfile.TarInfo]) -> None:
    for member in members:
        name = member.name
        if name.startswith("/") or ".." in Path(name).parts:
            raise ValueError(f"miembro de tar inseguro: {name}")
        if member.issym() or member.islnk():
            raise ValueError(f"el tar no puede contener enlaces: {name}")
        # tarfile.extractall en 3.12+ aún conviene filtrar datos absolutos.
        if member.name.startswith("\\"):
            raise ValueError(f"miembro de tar inseguro: {name}")


def manifest_bytes(metadata: PredictorMetadata) -> bytes:
    """Serialización JSON de la metadata, usada por tests y por el script de entrenamiento."""
    return json.dumps(asdict(metadata), indent=2).encode("utf-8")


def read_manifest_bytes(payload: bytes) -> dict:
    return json.loads(io.BytesIO(payload).read().decode("utf-8"))
