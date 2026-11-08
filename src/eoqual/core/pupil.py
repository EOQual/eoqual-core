"""
Pupille et front d'onde : grille polaire, pupille annulaire, polynômes de
Zernike (indexation et normalisation de Noll), PSF de diffraction d'une
phase de pupille.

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

Références : R. J. Noll, "Zernike polynomials and atmospheric
turbulence", *JOSA* 66(3), 207-211, 1976 ; M. Born, E. Wolf,
*Principles of Optics*, chap. 8-9 (diffraction de Fraunhofer).
"""
from __future__ import annotations

from math import factorial

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "polar_grid", "annular_pupil", "noll_indices", "zernike_radial", "zernike", "zernike_basis",
    "phase_from_coefficients", "psf_from_phase",
]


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

    Parameters
    ----------
    rho : NDArray
        Rayon normalisé (:func:`polar_grid`).
    obscuration : float, default 0
        Rapport du diamètre de l'obturation centrale à celui de la pupille,
        dans [0, 1[.
    """
    if not 0.0 <= obscuration < 1.0:
        raise ValueError(f"obscuration doit être dans [0, 1[, reçu {obscuration}.")
    return ((rho <= 1.0) & (rho >= obscuration)).astype(np.float64)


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


def phase_from_coefficients(
    coeffs_rad: NDArray[np.floating],
    basis: NDArray[np.floating],
    mask: NDArray[np.floating],
) -> NDArray[np.float64]:
    """
    Phase pupillaire ``φ = Σ_j a_j Z_j`` [rad], restreinte à la pupille
    (``coeffs_rad`` de forme ``(nterms,)``, ``basis`` de forme
    ``(nterms, N, N)``).
    """
    return np.tensordot(np.asarray(coeffs_rad, dtype=np.float64), basis, axes=(0, 0)) * mask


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
