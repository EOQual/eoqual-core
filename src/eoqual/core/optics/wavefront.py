"""
Front d'onde : conversions entre phase, écart de front d'onde,
défocalisation et rapport de Strehl.

Les fonctions sont indépendantes de l'unité de longueur : elles demandent
seulement que toutes les longueurs d'un même appel soient dans la même
unité (mètres, nanomètres, ou ondes avec ``wavelength = 1``).

==================================  =========================================
Passage                             Formule
==================================  =========================================
front d'onde ``W`` → phase ``φ``    ``φ = 2π W / λ``
défocalisation ``Δz`` → ``a₄``      ``a₄ = Δz / (16√3 N²)``
``a₄`` → crête-à-creux (PV)         ``PV = 2√3 a₄``
RMS ``σ`` → Strehl (Maréchal)       ``S ≈ exp(−(2π σ / λ)²)``
==================================  =========================================

``a₄`` est le coefficient du mode de défocalisation de Noll
``Z₄ = √3 (2ρ² − 1)`` (RMS 1 sur le disque unité), donc l'écart de front
d'onde RMS de la défocalisation sur une pupille pleine.

Défocalisation : un déplacement axial ``Δz`` du plan image, pour une
ouverture de travail ``N = f / D`` (espace image), produit le terme de
front d'onde ``W₀₂₀ ρ²`` avec ``W₀₂₀ = Δz / (8 N²)`` (approximation
paraxiale). Le terme ``W₀₂₀ ρ²`` vaut ``a₄ Z₄`` à un piston près, avec
``W₀₂₀ = 2√3 a₄`` : c'est aussi son PV sur la pupille pleine. Sur une
pupille annulaire d'obturation ``ε``, le PV effectif est
``W₀₂₀ (1 − ε²)``.

RMS sur une pupille réelle : les coefficients de Noll ne donnent l'écart
RMS par ``√(Σ a_j²)`` (piston exclu) que sur le disque plein, où les modes
sont orthonormés. Sur une pupille obstruée, il faut calculer l'écart sur
la carte elle-même (:func:`wavefront_rms`) ou passer par une base
orthonormée sur le masque (:func:`eoqual.core.optics.pupil.orthonormalize`).

Références : J. W. Goodman, *Introduction to Fourier Optics*, 4e éd.,
W. H. Freeman, 2017 (front d'onde et défocalisation) ; V. N. Mahajan,
"Strehl ratio for primary aberrations in terms of their aberration
variance", *JOSA* 73(6), 860, 1983, doi:10.1364/JOSA.73.000860 (forme
exponentielle de l'approximation de Maréchal).
"""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

__all__ = [
    "wavefront_to_phase", "phase_to_wavefront",
    "focal_shift_to_defocus", "defocus_to_focal_shift", "defocus_to_pv", "pv_to_defocus",
    "marechal_strehl", "rms_from_strehl", "wavefront_rms",
]

_SQRT3 = float(np.sqrt(3.0))


def _positive(name: str, value: float) -> None:
    if not value > 0:
        raise ValueError(f"{name} doit être strictement positif, reçu {value}.")


def wavefront_to_phase(wavefront: ArrayLike, wavelength: float) -> NDArray[np.float64]:
    """
    Phase ``φ = 2π W / λ`` [rad] d'un écart de front d'onde ``W`` (même
    unité que ``wavelength``). S'applique aussi aux coefficients de
    Zernike.
    """
    _positive("wavelength", wavelength)
    return 2.0 * np.pi * np.asarray(wavefront, dtype=np.float64) / wavelength


def phase_to_wavefront(phase: ArrayLike, wavelength: float) -> NDArray[np.float64]:
    """Inverse de :func:`wavefront_to_phase` : ``W = φ λ / (2π)``, dans l'unité de ``wavelength``."""
    _positive("wavelength", wavelength)
    return np.asarray(phase, dtype=np.float64) * wavelength / (2.0 * np.pi)


def focal_shift_to_defocus(focal_shift: ArrayLike, f_number: float) -> NDArray[np.float64]:
    """
    Coefficient de Zernike ``a₄`` (RMS, unité de ``focal_shift``) d'un
    déplacement axial ``Δz`` du plan image : ``a₄ = Δz / (16√3 N²)``.

    Parameters
    ----------
    focal_shift :
        Déplacement axial ``Δz`` du plan image (ou du détecteur).
    f_number :
        Ouverture de travail ``N = f / D`` dans l'espace image.

    Examples
    --------
    À F/10 et 550 nm, ``Δz = 0,44 mm`` donne environ 1 onde PV :

    >>> a4 = focal_shift_to_defocus(0.44e-3, 10.0)
    >>> round(float(defocus_to_pv(a4)) / 550e-9, 2)
    1.0
    """
    _positive("f_number", f_number)
    return np.asarray(focal_shift, dtype=np.float64) / (16.0 * _SQRT3 * f_number**2)


def defocus_to_focal_shift(defocus: ArrayLike, f_number: float) -> NDArray[np.float64]:
    """Inverse de :func:`focal_shift_to_defocus` : ``Δz = 16√3 N² a₄``."""
    _positive("f_number", f_number)
    return 16.0 * _SQRT3 * f_number**2 * np.asarray(defocus, dtype=np.float64)


def defocus_to_pv(defocus: ArrayLike) -> NDArray[np.float64]:
    """
    Crête-à-creux ``PV = W₀₂₀ = 2√3 a₄`` du mode de défocalisation sur la
    pupille pleine (même unité que ``defocus``).
    """
    return 2.0 * _SQRT3 * np.asarray(defocus, dtype=np.float64)


def pv_to_defocus(pv: ArrayLike) -> NDArray[np.float64]:
    """Inverse de :func:`defocus_to_pv` : ``a₄ = PV / (2√3)``."""
    return np.asarray(pv, dtype=np.float64) / (2.0 * _SQRT3)


def marechal_strehl(rms: ArrayLike, wavelength: float = 1.0) -> NDArray[np.float64]:
    """
    Rapport de Strehl approché ``S ≈ exp(−(2π σ / λ)²)`` d'un écart de
    front d'onde RMS ``σ`` (piston exclu).

    Valable pour les petites aberrations, ``σ ≲ λ/10`` (``S ≳ 0,7``).
    ``wavelength = 1`` (défaut) : ``rms`` en ondes.
    """
    _positive("wavelength", wavelength)
    return np.exp(-((2.0 * np.pi * np.asarray(rms, dtype=np.float64) / wavelength) ** 2))


def rms_from_strehl(strehl: ArrayLike, wavelength: float = 1.0) -> NDArray[np.float64]:
    """
    Inverse de :func:`marechal_strehl` : ``σ = (λ / 2π) √(−ln S)``, dans
    l'unité de ``wavelength`` (ondes par défaut).

    Raises
    ------
    ValueError
        ``strehl`` hors de ``]0, 1]``.
    """
    _positive("wavelength", wavelength)
    s = np.asarray(strehl, dtype=np.float64)
    if np.any((s <= 0) | (s > 1)):
        raise ValueError("strehl doit être dans ]0, 1].")
    return wavelength / (2.0 * np.pi) * np.sqrt(-np.log(s))


def wavefront_rms(wavefront: ArrayLike, mask: ArrayLike) -> float:
    """
    Écart RMS d'un front d'onde sur la pupille, piston exclu : écart-type
    de ``wavefront`` pondéré par ``mask``.

    Juste sur toute pupille (obturation, araignées, masque anti-crénelé
    à valeurs dans ``[0, 1]``), contrairement à ``√(Σ a_j²)`` qui suppose
    des modes orthonormés.

    Parameters
    ----------
    wavefront :
        Carte de front d'onde (ou de phase).
    mask :
        Transmission de la pupille, même forme, poids positifs.
    """
    w = np.asarray(mask, dtype=np.float64)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("mask doit être positif, de somme non nulle.")
    x = np.asarray(wavefront, dtype=np.float64)
    if x.shape != w.shape:
        raise ValueError("wavefront et mask doivent avoir la même forme.")
    mean = np.sum(w * x) / w.sum()
    return float(np.sqrt(np.sum(w * (x - mean) ** 2) / w.sum()))
