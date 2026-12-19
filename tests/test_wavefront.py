"""Tests de eoqual.core.optics.wavefront."""
import numpy as np
import pytest

from eoqual.core.optics.pupil import polar_grid, pupil_mask, zernike
from eoqual.core.optics.wavefront import (
    defocus_to_focal_shift, defocus_to_pv, focal_shift_to_defocus, marechal_strehl, phase_to_wavefront,
    pv_to_defocus, rms_from_strehl, wavefront_rms, wavefront_to_phase,
)


def test_phase_aller_retour():
    w = np.array([-100e-9, 0.0, 275e-9])
    np.testing.assert_allclose(wavefront_to_phase(550e-9, 550e-9), 2 * np.pi)
    np.testing.assert_allclose(phase_to_wavefront(wavefront_to_phase(w, 550e-9), 550e-9), w)
    with pytest.raises(ValueError):
        wavefront_to_phase(w, 0.0)


def test_defocalisation_une_onde_pv():
    # W020 = Δz / (8 N²) : Δz = 0,44 mm à F/10 donne 550 nm, une onde PV à 550 nm.
    a4 = focal_shift_to_defocus(0.44e-3, 10.0)
    np.testing.assert_allclose(defocus_to_pv(a4), 0.44e-3 / 800)
    np.testing.assert_allclose(defocus_to_focal_shift(a4, 10.0), 0.44e-3)
    np.testing.assert_allclose(pv_to_defocus(defocus_to_pv(a4)), a4)
    with pytest.raises(ValueError):
        focal_shift_to_defocus(1e-3, 0.0)


def test_pv_et_terme_w020_sur_la_carte():
    # a4 Z4 = W020 ρ² à un piston près, avec W020 = 2√3 a4 = PV de la carte.
    rho, theta = polar_grid(257)
    inside = rho <= 1
    a4 = 0.1
    w = a4 * zernike(4, rho, theta)
    pv = w[inside].max() - w[inside].min()
    np.testing.assert_allclose(pv, defocus_to_pv(a4), rtol=1e-3)
    np.testing.assert_allclose(w[inside] - w[inside][rho[inside] == 0], defocus_to_pv(a4) * rho[inside] ** 2,
                               atol=1e-12)


def test_marechal_et_inverse():
    rms = np.array([0.0, 0.05, 0.1])
    s = marechal_strehl(rms)
    np.testing.assert_allclose(s, np.exp(-(2 * np.pi * rms) ** 2))
    np.testing.assert_allclose(rms_from_strehl(s), rms, atol=1e-12)
    np.testing.assert_allclose(rms_from_strehl(marechal_strehl(55e-9, 550e-9), 550e-9), 55e-9)
    for bad in (0.0, 1.1):
        with pytest.raises(ValueError):
            rms_from_strehl(bad)


def test_rms_disque_plein_et_pupille_annulaire():
    rho, theta = polar_grid(513, 512)
    full = pupil_mask((513, 513), 256, supersample=1)
    w = 0.1 * zernike(4, rho, theta) + 0.05 * zernike(11, rho, theta)
    # Disque plein : √(Σ a²), à l'échantillonnage près.
    assert wavefront_rms(w, full) == pytest.approx(np.hypot(0.1, 0.05), rel=5e-3)
    # Pupille annulaire : l'écart vrai est l'écart-type de la carte sur l'anneau.
    ring = pupil_mask((513, 513), 256, obscuration=0.5, supersample=1)
    assert wavefront_rms(w, ring) == pytest.approx(np.std(w[ring > 0]), rel=1e-12)
    # Défocalisation seule sur l'anneau : écart RMS a4 (1 − ε²), pas a4.
    defocus = 0.1 * zernike(4, rho, theta)
    assert wavefront_rms(defocus, ring) == pytest.approx(0.1 * (1 - 0.5**2), rel=5e-3)
    # Le piston ne compte pas.
    assert wavefront_rms(w + 3.0, ring) == pytest.approx(wavefront_rms(w, ring), rel=1e-12)
    with pytest.raises(ValueError):
        wavefront_rms(w, np.zeros_like(w))
