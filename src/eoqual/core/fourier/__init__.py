"""
Fourier : TFD d'image et fonctions de transfert de noyaux.

- :mod:`eoqual.core.fourier.transform` : TFD sans artefacts de bord
  (décomposition périodique + lisse), translation sous-pixel,
  déquantification, spectre ;
- :mod:`eoqual.core.fourier.kernel`    : fonction de transfert d'un noyau
  (``psf2otf``), convolution circulaire.
"""

from . import kernel, transform  # noqa: F401

__all__ = ["kernel", "transform"]
