"""
Optique : pupille, PSF et FTM analytiques.

- :mod:`eoqual.core.optics.pupil` : grille polaire, pupille annulaire,
  polynômes de Zernike (Noll), PSF d'une phase de pupille ;
- :mod:`eoqual.core.optics.psf`   : Airy, profils intégrés sur le pixel,
  couverture sous-pixel, Strehl, profil radial, énergie encerclée ;
- :mod:`eoqual.core.optics.mtf`   : FTM analytiques (diffraction avec ou
  sans obstruction, pixel, filé, gigue, gaussienne, disque), coupure et Q.
"""

from . import mtf, psf, pupil  # noqa: F401

__all__ = ["mtf", "psf", "pupil"]
