"""
eoqual.core — Briques numériques communes aux modules EOQual.

Fonctions pures sur tableaux, sans entrées/sorties ni visualisation,
dépendant seulement de numpy et scipy, classées en sous-paquets :

- :mod:`eoqual.core.optics`     : pupille et Zernike (``pupil``), PSF
  (``psf``), FTM analytiques (``mtf``) ;
- :mod:`eoqual.core.fourier.transform`    : TFD sans artefacts de bord
  (``transform``), fonction de transfert d'un noyau (``kernel``) ;
- :mod:`eoqual.core.estimation` : FTM par bord (``edge``), niveau de bruit
  (``noise``) ;
- :mod:`eoqual.core.sensor`     : mosaïques de Bayer (``bayer``) ;
- :mod:`eoqual.core.image`      : retrait de tendance (``detrend``),
  tuiles (``tiling``).

Les modules s'importent par leur chemin complet :

>>> from eoqual.core.fourier.transform import perdecomp
>>> from eoqual.core.estimation.edge import frequency_at
>>> from eoqual.core.optics.mtf import diffraction_mtf
"""

__version__ = "0.7.0"
__title__ = "eoqual.core"
__description__ = "Shared numerical building blocks for EOQual modules"
__url__ = "https://github.com/EOQual/eoqual-core"
__uri__ = __url__
__doc__ = __description__ + " <" + __uri__ + ">"
__author__ = "Olivier Amram"
__email__ = "olivier.amram@free.fr"
__license__ = "MIT"
__copyright__ = "Copyright (c) 2026 Olivier Amram"

from . import estimation, fourier, image, optics, sensor  # noqa: F401

__all__ = ["estimation", "fourier", "image", "optics", "sensor"]
