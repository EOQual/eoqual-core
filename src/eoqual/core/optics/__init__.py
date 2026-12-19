"""
Optique : pupille, front d'onde, PSF et FTM analytiques.

- :mod:`eoqual.core.optics.pupil`     : grille polaire, pupille annulaire,
  polynômes de Zernike (Noll, noms usuels), base orthonormée sur une
  pupille réelle (Gram-Schmidt), PSF d'une phase de pupille ;
- :mod:`eoqual.core.optics.wavefront` : conversions phase ↔ front d'onde,
  défocalisation (Δz, a₄, PV), Maréchal, écart RMS sur une pupille ;
- :mod:`eoqual.core.optics.psf`       : Airy (pleine ou annulaire),
  profils intégrés sur le pixel, couverture sous-pixel, Strehl, profil
  radial, énergie encerclée, FTM d'une PSF échantillonnée ;
- :mod:`eoqual.core.optics.mtf`       : FTM analytiques (diffraction avec
  ou sans obstruction, pixel, filé, gigue, gaussienne, disque), coupure
  et Q.
"""

from . import mtf, psf, pupil, wavefront  # noqa: F401

__all__ = ["mtf", "psf", "pupil", "wavefront"]
