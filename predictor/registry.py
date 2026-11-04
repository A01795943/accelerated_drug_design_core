"""Registro de kinds de predictor. Los drivers se anotan con @register."""
from __future__ import annotations

from typing import Type

from predictor.base import SequencePredictor

_REGISTRY: dict[str, Type[SequencePredictor]] = {}


def register(cls: Type[SequencePredictor]) -> Type[SequencePredictor]:
    """Decorador: publica cls.kind en el registro."""
    kind = getattr(cls, "kind", None)
    if not kind or not isinstance(kind, str):
        raise ValueError(f"{cls.__name__} debe definir kind: ClassVar[str]")
    _REGISTRY[kind] = cls
    return cls


def get_predictor_class(kind: str) -> Type[SequencePredictor]:
    """Resuelve un kind. ValueError lista los kinds disponibles si no existe."""
    if kind not in _REGISTRY:
        known = ", ".join(available_kinds()) or "(ninguno)"
        raise ValueError(f"kind '{kind}' no está registrado. Disponibles: {known}")
    return _REGISTRY[kind]


def available_kinds() -> list[str]:
    """Kinds cuyo driver se importó sin error."""
    return sorted(_REGISTRY)
