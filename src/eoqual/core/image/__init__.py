"""
Utilitaires d'image : retrait de tendance, découpage en tuiles.

- :mod:`eoqual.core.image.detrend` : retrait d'un plan avant mesure ;
- :mod:`eoqual.core.image.tiling`  : découpage en tuiles.
"""

from . import detrend, tiling  # noqa: F401

__all__ = ["detrend", "tiling"]
