"""
Pupille et front d'onde : grille polaire, pupille annulaire, masque de
pupille de télescope (obturation, araignées, bords anti-crénelés), polynômes de
Zernike (indexation et normalisation de Noll, noms usuels), base
orthonormée sur une pupille réelle (Gram-Schmidt), PSF de diffraction
d'une phase de pupille.

Utilisé par eoqual-phaseretrieval (modèle direct des méthodes de
récupération de phase) et par eoqual-deconvolution (PSF paramétrique de
la déconvolution aveugle contrainte par l'optique).

Conventions :

- grille ``npix × npix`` centrée en ``npix // 2`` (convention de
  ``np.fft.fftshift`` : le centre de la pupille et celui de la PSF tombent
  sur le même pixel) ;
- ``rho = 1`` au bord de l'ouverture, ``theta`` angle polaire mesuré de
  l'axe des colonnes vers l'axe des lignes (``arctan2(y, x)``) ;
- polynômes de Zernike de Noll : valeur RMS 1 sur le disque unité
  (piston excepté, valeur 1), nuls hors du disque ; pour ``m ≠ 0``, un
  indice ``j`` pair porte ``cos(mθ)``, un indice impair ``sin(mθ)``.

Pupille réelle : sur une pupille obstruée ou portant des araignées, les
polynômes de Noll ne sont plus orthogonaux. :func:`orthonormalize`
construit une base orthonormée sur le masque, avec la matrice de
passage triangulaire qui relie ses coefficients à ceux de Noll.

Références : R. J. Noll, "Zernike polynomials and atmospheric
turbulence", *JOSA* 66(3), 207-211, 1976 ; M. Born, E. Wolf,
*Principles of Optics*, chap. 8-9 (diffraction de Fraunhofer) ;
V. N. Mahajan, "Zernike annular polynomials for imaging systems with
annular pupils", *JOSA* 71(1), 75-85, 1981 (base orthonormée d'une
pupille annulaire, que :func:`orthonormalize` retrouve numériquement) ;
G. H. Golub, C. F. Van Loan, *Matrix Computations*, 3e éd., Johns
Hopkins University Press, 1996, §5.2.8 (Gram-Schmidt modifié).
"""
from __future__ import annotations

from math import factorial
from typing import NamedTuple

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "NOLL_NAMES", "polar_grid", "annular_pupil", "pupil_mask", "noll_indices", "zernike_radial", "zernike",
    "zernike_basis", "OrthonormalBasis", "orthonormalize", "phase_from_coefficients",
    "psf_from_phase",
]

#: Noms usuels des premiers modes de Zernike, par indice de Noll. Les axes
#: suivent la convention du module : ``x`` le long des colonnes, ``y`` le
#: long des lignes ; ``astig_0`` porte ``cos 2θ``, ``astig_45`` ``sin 2θ``.
NOLL_NAMES: dict[int, str] = {
    1: "piston", 2: "tilt_x", 3: "tilt_y", 4: "defocus", 5: "astig_45", 6: "astig_0",
    7: "coma_y", 8: "coma_x", 9: "trefoil_y", 10: "trefoil_x", 11: "spherical",
}


def polar_grid(npix: int, aperture_px: int | None = None) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """
    Grille polaire ``(rho, theta)`` centrée en ``npix // 2``, ``rho = 1``
    au bord d'une ouverture de diamètre ``aperture_px`` (rayon
    ``aperture_px // 2``) à l'intérieur d'un cadre ``npix × npix``.

    ``rho`` n'est pas borné à 1 : un masque se définit par ``rho <= 1``.

    Parameters
    ----------
    npix : int
        Côté du cadre [px].
    aperture_px : int, optional
        Diamètre de l'ouverture [px] ; ``None`` : l'ouverture remplit le
        cadre (``aperture_px = npix``).

    Raises
    ------
    ValueError
        ``aperture_px`` plus grand que ``npix`` ou inférieur à 2.
    """
    if aperture_px is None:
        aperture_px = npix
    if aperture_px > npix:
        raise ValueError(f"aperture_px ({aperture_px}) ne peut pas dépasser npix ({npix}).")
    if aperture_px < 2:
        raise ValueError(f"aperture_px ({aperture_px}) doit être >= 2.")
    y, x = np.indices((npix, npix)) - npix // 2
    rho = np.sqrt(x**2 + y**2) / (aperture_px // 2)
    theta = np.arctan2(y, x)
    return rho, theta


def annular_pupil(rho: NDArray[np.floating], obscuration: float = 0.0) -> NDArray[np.float64]:
    """
    Masque binaire d'une pupille circulaire (``obscuration = 0``) ou
    annulaire : ``obscuration ≤ rho ≤ 1``.

    .. deprecated::
        Utiliser :func:`pupil_mask`, générateur unique de pupille d'EOQual :
        ``pupil_mask((N, N), aperture_px // 2, obscuration=ε,
        supersample=1)`` donne le même masque que
        ``annular_pupil(polar_grid(N, aperture_px)[0], ε)``.

    Parameters
    ----------
    rho : NDArray
        Rayon normalisé (:func:`polar_grid`).
    obscuration : float, default 0
        Rapport du diamètre de l'obturation centrale à celui de la pupille,
        dans [0, 1[.
    """
    import warnings

    warnings.warn("annular_pupil est obsolète : utiliser pupil_mask (générateur unique de pupille).",
                  DeprecationWarning, stacklevel=2)
    if not 0.0 <= obscuration < 1.0:
        raise ValueError(f"obscuration doit être dans [0, 1[, reçu {obscuration}.")
    return ((rho <= 1.0) & (rho >= obscuration)).astype(np.float64)


def pupil_mask(
    shape: tuple[int, int],
    radius: float,
    *,
    center: tuple[float, float] | None = None,
    obscuration: float = 0.0,
    spiders: int = 0,
    spider_width: float = 0.0,
    spider_angle: float = 0.0,
    supersample: int = 4,
    spider_supersample: int | None = None,
) -> NDArray[np.float64]:
    """
    Transmission d'une pupille de télescope : disque de rayon ``radius``
    [px], obturation centrale et bras d'araignée, bords anti-crénelés.

    Chaque pixel vaut la fraction de sa surface dans la pupille, calculée
    sur ``supersample × supersample`` sous-pixels
    (:func:`eoqual.core.optics.psf.supersampled_coverage`) : un bras fin ou
    un bord ne dépend pas de l'alignement sous-pixel de la grille.

    Les bras sont des **demi-droites** partant du centre (comme les
    supports d'un miroir secondaire), ``spiders`` bras régulièrement
    répartis, le premier à l'angle ``spider_angle`` (même convention que
    ``theta`` de :func:`polar_grid` : depuis l'axe des colonnes vers
    l'axe des lignes). Un nombre impair de bras rend la pupille non
    centrosymétrique.

    Parameters
    ----------
    shape : tuple[int, int]
        Taille ``(H, W)`` de la grille.
    radius : float
        Rayon de la pupille [px] (réel).
    center : tuple[float, float], optional
        Centre ``(y0, x0)`` [px] ; défaut ``(H // 2, W // 2)``, convention
        de ``np.fft.fftshift`` comme :func:`polar_grid`.
    obscuration : float, default 0
        Rapport du diamètre de l'obturation centrale à celui de la pupille,
        dans [0, 1[.
    spiders : int, default 0
        Nombre de bras d'araignée.
    spider_width : float, default 0
        Largeur **totale** d'un bras, en fraction du **diamètre** de la
        pupille.
    spider_angle : float, default 0
        Angle du premier bras [rad].
    supersample : int, default 4
        Sous-pixels par côté ; 1 donne un masque binaire.
    spider_supersample : int, optional
        Sous-pixels par côté pour les seuls bras ; défaut : ``supersample``
        (contour et bras évalués ensemble). Une valeur différente évalue
        les bras à part et multiplie : transmission du contour × (1 −
        couverture des bras). Sert à garder un contour binaire, assez
        précis pour une grande pupille, avec des bras fins anti-crénelés,
        dont la transmission binaire dépendrait de l'alignement
        sous-pixel de la grille.

    Returns
    -------
    NDArray
        Transmission dans [0, 1], forme ``shape``.

    Examples
    --------
    >>> m = pupil_mask((64, 64), 30.0, obscuration=0.3, spiders=4, spider_width=0.02)
    >>> m.shape, float(m.max())
    ((64, 64), 1.0)
    """
    from .psf import supersampled_coverage

    if radius <= 0:
        raise ValueError(f"radius doit être strictement positif, reçu {radius}.")
    if not 0.0 <= obscuration < 1.0:
        raise ValueError(f"obscuration doit être dans [0, 1[, reçu {obscuration}.")
    if spiders < 0 or spider_width < 0:
        raise ValueError("spiders et spider_width doivent être positifs ou nuls.")
    if spider_supersample is None:
        spider_supersample = supersample
    if supersample < 1 or spider_supersample < 1:
        raise ValueError("supersample et spider_supersample doivent valoir au moins 1.")
    if center is None:
        center = (shape[0] // 2, shape[1] // 2)
    half_width = spider_width * radius          # demi-largeur [px] = largeur × diamètre / 2
    angles = spider_angle + 2 * np.pi * np.arange(spiders) / max(spiders, 1)
    directions = [(np.cos(a), np.sin(a)) for a in angles] if spider_width > 0 else []

    def contour(y, x):
        r = np.hypot(y, x) / radius
        return (r <= 1.0) & (r >= obscuration)

    def arms(y, x):
        out = np.zeros(np.broadcast(y, x).shape, dtype=bool)
        for cx, cy in directions:
            along = x * cx + y * cy                  # abscisse le long du bras
            across = np.abs(-x * cy + y * cx)        # distance à son axe
            out |= (along > 0) & (across < half_width)
        return out

    shape, center = tuple(shape), tuple(center)
    if not directions:
        return supersampled_coverage(contour, shape, center, supersample)
    if spider_supersample == supersample:
        return supersampled_coverage(lambda y, x: contour(y, x) & ~arms(y, x), shape, center, supersample)
    return (supersampled_coverage(contour, shape, center, supersample)
            * (1.0 - supersampled_coverage(arms, shape, center, spider_supersample)))


def noll_indices(j: int) -> tuple[int, int]:
    """
    Ordre radial ``n`` et fréquence azimutale signée ``m`` du polynôme de
    Zernike d'indice de Noll ``j ≥ 1`` (``m > 0`` : cosinus, ``m < 0`` :
    sinus).

    Dans la rangée ``n``, les ``|m|`` croissent (``n mod 2``, puis par
    paires) ; un ``j`` pair porte le cosinus, un ``j`` impair le sinus
    (Noll 1976, tableau 1).

    >>> [noll_indices(j) for j in range(1, 7)]
    [(0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2)]
    """
    if j < 1:
        raise ValueError(f"L'indice de Noll doit être ≥ 1, reçu {j}.")
    n = 0
    while (n + 1) * (n + 2) // 2 < j:
        n += 1
    k = j - n * (n + 1) // 2 - 1                    # rang dans la rangée n (0 ≤ k ≤ n)
    m_abs = 2 * ((k + 1) // 2) if n % 2 == 0 else 1 + 2 * (k // 2)   # 0,2,2,4,4… ou 1,1,3,3…
    if m_abs == 0:
        return n, 0
    return n, (m_abs if j % 2 == 0 else -m_abs)


def zernike_radial(n: int, m: int, rho: NDArray[np.floating]) -> NDArray[np.float64]:
    """
    Polynôme radial ``R_n^|m|(rho) = Σ_k (−1)^k (n−k)! / (k! ((n+|m|)/2−k)! ((n−|m|)/2−k)!) rho^(n−2k)``.
    """
    m = abs(m)
    if (n - m) % 2 or m > n:
        raise ValueError(f"(n, m) = ({n}, {m}) invalide : n − |m| doit être pair et positif.")
    rho = np.asarray(rho, dtype=np.float64)
    out = np.zeros_like(rho)
    for k in range((n - m) // 2 + 1):
        c = (-1) ** k * factorial(n - k) / (factorial(k) * factorial((n + m) // 2 - k) * factorial((n - m) // 2 - k))
        out += c * rho ** (n - 2 * k)
    return out


def zernike(j: int, rho: NDArray[np.floating], theta: NDArray[np.floating]) -> NDArray[np.float64]:
    """
    Polynôme de Zernike d'indice de Noll ``j`` normalisé RMS 1 sur le disque
    unité (``√(n+1)`` pour ``m = 0``, ``√(2(n+1))`` sinon), nul hors du
    disque (``rho > 1``).
    """
    n, m = noll_indices(j)
    rho = np.asarray(rho, dtype=np.float64)
    radial = zernike_radial(n, m, rho)
    if m == 0:
        out = np.sqrt(n + 1) * radial
    elif m > 0:
        out = np.sqrt(2 * (n + 1)) * radial * np.cos(m * theta)
    else:
        out = np.sqrt(2 * (n + 1)) * radial * np.sin(-m * theta)
    return np.where(rho <= 1.0, out, 0.0)


def zernike_basis(
    nterms: int,
    npix: int | None = None,
    *,
    rho: NDArray[np.floating] | None = None,
    theta: NDArray[np.floating] | None = None,
) -> NDArray[np.float64]:
    """
    Cube des ``nterms`` premiers polynômes de Zernike (Noll ``j = 1`` à
    ``nterms``), forme ``(nterms,) + rho.shape``.

    Parameters
    ----------
    nterms : int
        Nombre de modes, piston compris.
    npix : int, optional
        Sans ``rho``/``theta`` : disque inscrit dans un cadre ``npix ×
        npix``, centré en ``(npix − 1) / 2`` et de rayon ``(npix − 1) / 2``
        (la grille de ``poppy.zernike.zernike_basis(npix=...)``, que cette
        fonction reproduit à la précision machine).
    rho, theta : NDArray, optional
        Grille polaire explicite (:func:`polar_grid` pour une ouverture
        plus petite que le cadre).
    """
    if (rho is None) != (theta is None):
        raise ValueError("rho et theta se donnent ensemble.")
    if rho is None:
        if npix is None:
            raise ValueError("Donner npix, ou rho et theta.")
        x = (np.arange(npix, dtype=np.float64) - (npix - 1) / 2.0) / ((npix - 1) / 2.0)
        xx, yy = np.meshgrid(x, x)
        rho, theta = np.sqrt(xx**2 + yy**2), np.arctan2(yy, xx)
    rho = np.asarray(rho, dtype=np.float64)
    if np.shape(theta) != rho.shape:
        raise ValueError("rho et theta doivent avoir la même forme.")
    return np.stack([zernike(j, rho, theta) for j in range(1, nterms + 1)])


class OrthonormalBasis(NamedTuple):
    """
    Base orthonormée sur un masque, résultat de :func:`orthonormalize`.

    Des coefficients de Noll ``a`` donnent les coefficients ``c = r @ a``
    dans la base orthonormée ; le retour se fait par
    ``scipy.linalg.solve_triangular(r, c)`` quand aucun mode n'a été écarté.
    """

    #: Modes orthonormés ``(k, N, N)``, nuls hors du masque.
    modes: NDArray[np.float64]
    #: Matrice de passage ``(k, nterms)``, triangulaire supérieure sur les
    #: colonnes retenues : ``basis[j] · mask = Σ_i r[i, j] modes[i]``.
    r: NDArray[np.float64]
    #: Indices (dans ``basis``, à partir de 0) des modes retenus, dans
    #: l'ordre de ``modes``.
    kept: NDArray[np.intp]


def orthonormalize(
    basis: NDArray[np.floating],
    mask: NDArray[np.floating],
    *,
    drop_dependent: bool = False,
    rtol: float = 1e-10,
) -> OrthonormalBasis:
    """
    Orthonormalise une base de modes sur un masque de pupille, par
    Gram-Schmidt modifié avec une seconde passe de réorthogonalisation.

    Le produit scalaire est la moyenne pondérée par le masque,
    ``<a|b> = Σ a b w / Σ w`` : sur le disque plein, les polynômes de Noll
    sont déjà orthonormés pour ce produit (à l'échantillonnage près). Un
    mode garde son ordre et son signe : le mode ``i`` est la partie de
    ``basis[i]`` orthogonale aux précédents, normalisée. Avec le piston en
    tête, le premier mode est la constante 1 et le coefficient de tout
    front d'onde sur les modes suivants donne son écart RMS, piston exclu,
    par ``√(Σ_{i≥1} c_i²)``.

    Parameters
    ----------
    basis :
        Modes de départ ``(nterms, N, N)``, typiquement
        :func:`zernike_basis`.
    mask :
        Transmission de la pupille ``(N, N)``, binaire ou à valeurs dans
        ``[0, 1]`` (pupille anti-crénelée).
    drop_dependent : bool, default False
        Mode dont la partie orthogonale aux précédents a une norme
        inférieure à ``rtol`` fois sa norme initiale (linéairement
        dépendant sur ce masque) : ``False`` lève une erreur, ``True``
        l'écarte (il n'apparaît pas dans ``kept``).
    rtol : float, default 1e-10
        Seuil relatif de dépendance linéaire.

    Raises
    ------
    ValueError
        Masque vide ou négatif, formes incompatibles, ou mode dépendant
        avec ``drop_dependent=False``.
    """
    b = np.asarray(basis, dtype=np.float64)
    w = np.asarray(mask, dtype=np.float64)
    if b.ndim != 3 or b.shape[1:] != w.shape:
        raise ValueError("basis doit être de forme (nterms,) + mask.shape.")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("mask doit être positif, de somme non nulle.")
    weights = w / w.sum()

    def dot(u, v):
        return float(np.sum(u * v * weights))

    nterms = b.shape[0]
    modes: list[NDArray[np.float64]] = []
    r = np.zeros((nterms, nterms))
    kept: list[int] = []
    for j in range(nterms):
        v = b[j] * (w > 0)
        norm0 = np.sqrt(dot(v, v))
        coeffs = np.zeros(len(modes))
        for _ in range(2):                       # seconde passe : stabilité numérique
            for i, q in enumerate(modes):
                p = dot(v, q)
                coeffs[i] += p
                v = v - p * q
        norm = np.sqrt(dot(v, v))
        if norm0 == 0 or norm < rtol * norm0:
            if drop_dependent:
                continue
            raise ValueError(
                f"Le mode d'indice {j} (Noll {j + 1} pour une base de Zernike) est linéairement "
                "dépendant des précédents sur ce masque : réduire nterms ou mieux échantillonner "
                "la pupille, ou passer drop_dependent=True."
            )
        r[: len(modes), j] = coeffs
        r[len(modes), j] = norm
        modes.append(v / norm)
        kept.append(j)
    k = len(modes)
    for j in range(nterms):                      # colonnes des modes écartés
        if j not in kept:
            v = b[j] * (w > 0)
            r[:k, j] = [dot(v, q) for q in modes]
    stack = np.stack(modes) if modes else np.zeros((0,) + w.shape)
    return OrthonormalBasis(stack, r[:k], np.asarray(kept, dtype=np.intp))


def phase_from_coefficients(
    coeffs_rad: NDArray[np.floating],
    basis: NDArray[np.floating],
    mask: NDArray[np.floating],
) -> NDArray[np.float64]:
    """
    Phase pupillaire ``φ = Σ_j a_j Z_j`` [rad], restreinte au support de la
    pupille ``mask > 0`` (``coeffs_rad`` de forme ``(nterms,)``, ``basis``
    de forme ``(nterms, N, N)``).

    La phase n'est pas pondérée par la transmission : sur un masque
    anti-crénelé, un pixel de bord transmet ``t · exp(iφ)`` (amplitude
    réduite, phase entière, :func:`psf_from_phase`), et non
    ``exp(i t φ)``.
    """
    support = np.asarray(mask) > 0
    return np.tensordot(np.asarray(coeffs_rad, dtype=np.float64), basis, axes=(0, 0)) * support


def psf_from_phase(phase_rad: NDArray[np.floating], mask: NDArray[np.floating]) -> NDArray[np.float64]:
    """
    PSF de Fraunhofer ``|TF(P · exp(iφ))|²`` d'une pupille de transmission
    ``mask`` et de phase ``phase_rad``, somme 1, centrée en ``N // 2``.

    Échantillonnage : avec une ouverture de ``D_px`` pixels dans un cadre
    de ``N`` pixels, un pixel de la PSF vaut ``(D_px / N) · λ/D`` ; le
    facteur de sur-échantillonnage par rapport à Nyquist est ``N / (2 D_px)``.
    """
    pupil = mask * np.exp(1j * np.asarray(phase_rad, dtype=np.float64))
    focal = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(pupil)))
    psf = np.abs(focal) ** 2
    return psf / psf.sum()
