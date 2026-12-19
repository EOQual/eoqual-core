"""
Estimation sur image : FTM par bord, niveau de bruit.

- :mod:`eoqual.core.estimation.edge`  : profil de bord → ESF → LSF → MTF,
  MTF50, FWHM, RER ;
- :mod:`eoqual.core.estimation.noise` : écart-type d'un bruit blanc
  (Donoho & Johnstone).
"""

from . import edge, noise  # noqa: F401

__all__ = ["edge", "noise"]
