"""
FTM analytiques des contributeurs élémentaires d'un système imageur.

Toutes les fonctions sont des formules fermées, évaluées élément par
élément sur un tableau de fréquences ``f`` en **cycles par pixel**
(Nyquist = 0,5) ; les longueurs (flou, gigue, rayon) sont en **pixels**.
Elles valent 1 en fréquence nulle.

- :func:`diffraction_mtf` : pupille circulaire, avec ou sans obstruction
  centrale, sans aberration ;
- :func:`pixel_mtf` : intégration sur un pixel carré (par axe) ;
- :func:`motion_mtf` : filé, mouvement linéaire uniforme (par axe) ;
- :func:`gaussian_mtf` / :func:`jitter_mtf` : flou gaussien, gigue ;
- :func:`disk_mtf` : disque uniforme (défocalisation géométrique) ;
- :func:`nonoptical_otf` : FTO 2D du flou hors optique (gigue, diffusion,
  filé orienté) sur la grille de fréquences d'une FFT, éventuellement plus
  fine que le pixel ;
- :func:`cutoff_frequency`, :func:`q_parameter` : coupure optique et
  facteur d'échantillonnage Q ;
- :func:`gaussian_sigma_for_mtf` : écart-type gaussien donnant une FTM
  visée à une fréquence.

Les fonctions isotropes (diffraction, gaussienne, disque) prennent la
fréquence **radiale** ``f = √(fx² + fy²)``. Les fonctions de pixel et de
filé sont séparables et s'appliquent **le long d'un axe** : la FTM 2D d'un
pixel carré est ``pixel_mtf(fx) * pixel_mtf(fy)``. La FTM d'une chaîne est
le produit des FTM de ses contributeurs.

Les paramètres de longueur (``length``, ``sigma``, ``radius``) peuvent
être des tableaux : ils se combinent avec ``f`` selon les règles de
diffusion de numpy (``broadcasting``), ce qui évalue d'un coup une FTM
pour de nombreux tirages (Monte-Carlo).

Celles qui peuvent changer de signe (pixel, filé, disque) renvoient par
défaut le module ; ``signed=True`` donne la fonction de transfert signée
(OTF réelle), dont le signe négatif traduit une inversion de contraste.

>>> import numpy as np
>>> from eoqual.core.optics.mtf import diffraction_mtf, pixel_mtf, q_parameter
>>> f = np.linspace(0, 0.5, 6)
>>> q = q_parameter(wavelength=0.65e-6, f_number=10.0, pitch=6.5e-6)  # Q = 1
>>> system = diffraction_mtf(f, cutoff=1 / q) * pixel_mtf(f)
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "cutoff_frequency",
    "q_parameter",
    "diffraction_mtf",
    "pixel_mtf",
    "motion_mtf",
    "gaussian_mtf",
    "jitter_mtf",
    "gaussian_sigma_for_mtf",
    "disk_mtf",
    "nonoptical_otf",
]


def _as_float(f: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(f, dtype=float)


# ------------------------------------------------------------- coupure, Q
def cutoff_frequency(wavelength: float, f_number: float, pitch: float) -> float:
    """
    Fréquence de coupure de la diffraction, en cycles par pixel.

    ``f_c = p / (λ N)`` : la coupure ``1 / (λ N)`` (cycles par unité de
    longueur dans le plan focal) multipliée par le pas ``p``. Vaut
    ``1 / Q``.

    Parameters
    ----------
    wavelength, pitch :
        Longueur d'onde et pas du détecteur, même unité (m).
    f_number :
        Nombre d'ouverture ``N = f / D``.
    """
    return 1.0 / q_parameter(wavelength, f_number, pitch)


def q_parameter(wavelength: float, f_number: float, pitch: float) -> float:
    """
    Facteur d'échantillonnage ``Q = λ N / p`` (Fiete, 1999).

    ``Q = 2`` : la coupure optique tombe au Nyquist (pas de repliement) ;
    ``Q < 2`` : sous-échantillonnage de la PSF, repliement possible.
    """
    if wavelength <= 0 or f_number <= 0 or pitch <= 0:
        raise ValueError("wavelength, f_number et pitch doivent être > 0")
    return wavelength * f_number / pitch


# ------------------------------------------------------------- diffraction
def _circle_overlap(r1: float, r2: float, d: NDArray[np.float64]) -> NDArray[np.float64]:
    """Aire d'intersection de deux disques de rayons ``r1``, ``r2`` à distance ``d``."""
    d = np.abs(d)
    out = np.zeros_like(d)
    inside = d <= abs(r1 - r2)
    out[inside] = np.pi * min(r1, r2) ** 2
    part = (d > abs(r1 - r2)) & (d < r1 + r2)
    if np.any(part):
        dp = d[part]
        c1 = np.clip((dp**2 + r1**2 - r2**2) / (2 * dp * r1), -1.0, 1.0)
        c2 = np.clip((dp**2 + r2**2 - r1**2) / (2 * dp * r2), -1.0, 1.0)
        k = (-dp + r1 + r2) * (dp + r1 - r2) * (dp - r1 + r2) * (dp + r1 + r2)
        out[part] = r1**2 * np.arccos(c1) + r2**2 * np.arccos(c2) - 0.5 * np.sqrt(np.maximum(k, 0.0))
    return out


def diffraction_mtf(f: ArrayLike, cutoff: float, obstruction: float = 0.0) -> NDArray[np.float64]:
    """
    FTM de diffraction d'une pupille circulaire sans aberration.

    Autocorrélation normalisée de la pupille (Goodman). Sans obstruction,
    ``(2/π) [arccos ν − ν √(1 − ν²)]`` avec ``ν = f / cutoff``, nulle
    au-delà de la coupure. Avec une obstruction centrale de rapport ``ε``,
    la pupille est la différence d'un disque de rayon 1 et d'un disque de
    rayon ``ε`` ; son autocorrélation est
    ``[A(1, 1) + A(ε, ε) − 2 A(1, ε)] / (π (1 − ε²))``, où ``A(r₁, r₂)``
    est l'aire commune de deux disques dont les centres sont à ``2ν``
    (O'Neill, 1956).

    Parameters
    ----------
    f :
        Fréquence radiale [cycles/pixel].
    cutoff :
        Coupure ``p / (λ N)`` [cycles/pixel] (voir :func:`cutoff_frequency`).
    obstruction :
        Rapport ``ε`` des diamètres de l'obstruction et de la pupille,
        ``0 ≤ ε < 1``. Les bras d'araignée ne sont pas pris en compte.

    Returns
    -------
    NDArray
        FTM dans [0, 1], même forme que ``f``.
    """
    if cutoff <= 0:
        raise ValueError("cutoff doit être > 0")
    if not 0.0 <= obstruction < 1.0:
        raise ValueError("obstruction doit être dans [0, 1[")
    f = _as_float(f)
    nu = np.minimum(np.abs(f) / cutoff, 1.0)
    if obstruction == 0.0:
        return (2.0 / np.pi) * (np.arccos(nu) - nu * np.sqrt(1.0 - nu**2))
    eps = float(obstruction)
    d = np.atleast_1d(2.0 * nu)
    otf = _circle_overlap(1.0, 1.0, d) + _circle_overlap(eps, eps, d) - 2.0 * _circle_overlap(1.0, eps, d)
    otf = np.maximum(otf / (np.pi * (1.0 - eps**2)), 0.0)
    return otf.reshape(f.shape)


# ------------------------------------------------------------- détecteur, mouvement
def pixel_mtf(f: ArrayLike, fill_factor: float = 1.0, *, signed: bool = False) -> NDArray[np.float64]:
    """
    FTM d'intégration sur un pixel carré, le long d'un axe : ``sinc(c f)``.

    ``c`` est la largeur active du pixel en pas d'échantillonnage (facteur
    de remplissage linéaire) ; ``sinc(x) = sin(πx) / (πx)``. Pour
    ``c = 1`` : 0,637 (``2/π``) au Nyquist, premier zéro à 1 cycle/pixel.
    FTM 2D : ``pixel_mtf(fx) * pixel_mtf(fy)``.
    """
    if not 0.0 < fill_factor <= 1.0:
        raise ValueError("fill_factor doit être dans ]0, 1]")
    otf = np.sinc(fill_factor * _as_float(f))
    return otf if signed else np.abs(otf)


def motion_mtf(f: ArrayLike, length: ArrayLike, *, signed: bool = False) -> NDArray[np.float64]:
    """
    FTM d'un filé (mouvement linéaire uniforme de ``length`` pixels pendant
    l'intégration), le long de la direction du mouvement : ``sinc(d f)``.

    Perpendiculairement au mouvement, la FTM vaut 1. Pour un mouvement
    d'un pixel, identique à :func:`pixel_mtf` avec ``fill_factor = 1``.
    ``length`` peut être signé (sens du mouvement) : ``sinc`` étant paire,
    le signe est sans effet.
    """
    otf = np.sinc(_as_float(length) * _as_float(f))
    return otf if signed else np.abs(otf)


# ------------------------------------------------------------- flous gaussiens
def gaussian_mtf(f: ArrayLike, sigma: ArrayLike) -> NDArray[np.float64]:
    """
    FTM d'une PSF gaussienne isotrope d'écart-type ``sigma`` pixels (par
    axe) : ``exp(−2 π² σ² f²)``.

    Modèle commode d'une optique réelle, d'une diffusion, d'un flou de
    traitement ; voir aussi :func:`jitter_mtf`.
    """
    sigma = _as_float(sigma)
    if np.any(sigma < 0):
        raise ValueError("sigma doit être ≥ 0")
    return np.exp(-2.0 * (np.pi * sigma * _as_float(f)) ** 2)


def jitter_mtf(f: ArrayLike, sigma: ArrayLike) -> NDArray[np.float64]:
    """
    FTM d'une gigue (vibrations de ligne de visée aléatoires, rapides
    devant le temps d'intégration) d'écart-type ``sigma`` pixels par axe :
    ``exp(−2 π² σ² f²)``.

    Même formule que :func:`gaussian_mtf` : la distribution des
    déplacements est supposée gaussienne. Un mouvement lent et régulier est
    un filé (:func:`motion_mtf`), pas une gigue.
    """
    return gaussian_mtf(f, sigma)


def gaussian_sigma_for_mtf(value: float, f: float) -> float:
    """
    Écart-type ``σ`` [px] d'une gaussienne dont la FTM vaut ``value`` à la
    fréquence ``f`` [cycles/pixel] : ``σ = √(−ln value / (2 π² f²))``.

    Exemple : ``gaussian_sigma_for_mtf(0.3, 0.5)`` donne la gaussienne qui
    vaut 0,3 au Nyquist.
    """
    if not 0.0 < value <= 1.0:
        raise ValueError("value doit être dans ]0, 1]")
    if f <= 0:
        raise ValueError("f doit être > 0")
    return float(np.sqrt(-np.log(value) / (2.0 * np.pi**2 * f**2)))


# ------------------------------------------------------------- disque
def disk_mtf(f: ArrayLike, radius: ArrayLike, *, signed: bool = False) -> NDArray[np.float64]:
    """
    FTM d'une PSF en disque uniforme de rayon ``radius`` pixels :
    ``2 J₁(2π R f) / (2π R f)``.

    Modèle géométrique d'une défocalisation forte (devant la diffraction) ;
    premier zéro à ``f = 0,610 / R``. Pour une défocalisation faible, le
    modèle de diffraction (phase de pupille, :mod:`eoqual.core.optics.pupil`) est
    nécessaire.
    """
    from scipy.special import j1

    radius = _as_float(radius)
    if np.any(radius < 0):
        raise ValueError("radius doit être ≥ 0")
    x = 2.0 * np.pi * radius * np.abs(_as_float(f))
    with np.errstate(divide="ignore", invalid="ignore"):
        otf = np.where(x == 0.0, 1.0, 2.0 * j1(x) / np.where(x == 0.0, 1.0, x))
    return otf if signed else np.abs(otf)



# ------------------------------------------------------------- flou hors optique, grille 2D
def nonoptical_otf(
    n: int,
    oversample: int = 1,
    *,
    jitter_sigma: float = 0.0,
    smear_length: float = 0.0,
    smear_angle: float = 0.0,
    diffusion_sigma: float = 0.0,
) -> NDArray[np.float64]:
    """
    FTO 2D du flou hors optique sur la grille de fréquences d'une FFT
    ``n × n`` (ordre de ``np.fft.fftfreq``), dont l'échantillon vaut
    ``1 / oversample`` pixel du détecteur : produit de :func:`jitter_mtf`
    (``jitter_sigma``), de :func:`gaussian_mtf` (diffusion dans le
    détecteur, ``diffusion_sigma``) et de :func:`motion_mtf` signée le long
    de la direction ``smear_angle`` [rad, depuis l'axe des colonnes]
    (filé de ``smear_length``) ; longueurs en pixels du détecteur.

    Multipliée par la FFT d'une PSF échantillonnée sur cette grille, elle
    applique le flou hors optique avant l'intégration sur le pixel, comme
    dans ``eoqual.deconvolution.psf.optical_psf`` et le modèle d'instrument
    d'``eoqual.phaseretrieval``. Vaut 1 partout si les trois termes sont
    nuls. Pour ``n`` impair, elle est hermitienne et la PSF filtrée reste
    réelle ; pour ``n`` pair, la ligne de Nyquist n'a pas de fréquence
    opposée et un filé oblique y rend une petite partie imaginaire, à
    écarter (partie réelle).

    Examples
    --------
    >>> otf = nonoptical_otf(64, 3, jitter_sigma=0.4)
    >>> otf.shape, float(otf[0, 0])
    ((64, 64), 1.0)
    """
    if n < 1 or oversample < 1:
        raise ValueError("n et oversample doivent être ≥ 1")
    for name, v in (("jitter_sigma", jitter_sigma), ("smear_length", smear_length),
                    ("diffusion_sigma", diffusion_sigma)):
        if v < 0:
            raise ValueError(f"{name} doit être ≥ 0")
    fy = np.fft.fftfreq(n)[:, None] * oversample                # cycles par pixel du détecteur
    fx = np.fft.fftfreq(n)[None, :] * oversample
    otf = np.ones((n, n))
    if jitter_sigma > 0 or diffusion_sigma > 0:
        fr = np.hypot(fx, fy)
        if jitter_sigma > 0:
            otf = otf * jitter_mtf(fr, jitter_sigma)
        if diffusion_sigma > 0:
            otf = otf * gaussian_mtf(fr, diffusion_sigma)
    if smear_length > 0:
        otf = otf * motion_mtf(fx * np.cos(smear_angle) + fy * np.sin(smear_angle), smear_length, signed=True)
    return otf
