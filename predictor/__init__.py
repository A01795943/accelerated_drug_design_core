"""Paquete de predictores por backbone. Los drivers opcionales no rompen el import."""
from __future__ import annotations

import logging

from predictor.registry import available_kinds, get_predictor_class, register

logger = logging.getLogger(__name__)


def _import_optional_drivers() -> None:
    """Importa cada driver para que se auto-registre. Si falta la librería, solo avisa."""
    for module_name in ("predictor.drivers.h2o_automl", "predictor.drivers.flaml_automl"):
        try:
            __import__(module_name)
        except ImportError as exc:
            logger.warning("Driver %s no disponible; queda fuera de available_kinds: %s", module_name, exc)


_import_optional_drivers()

__all__ = ["available_kinds", "get_predictor_class", "register"]
