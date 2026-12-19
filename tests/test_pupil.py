"""Tests de eoqual.core.optics.pupil."""
import numpy as np
import pytest

from eoqual.core.optics.psf import airy_psf, encircled_energy
from eoqual.core.optics.pupil import (
    annular_pupil, noll_indices, phase_from_coefficients, polar_grid, psf_from_phase, zernike, zernike_basis,
)


def test_noll_table():
    # Noll (1976), tableau 1
    expected = [(0, 0), (1, 1), (1, -1), (2, 0), (2, -2), (2, 2), (3, -1), (3, 1), (3, -3), (3, 3),
                (4, 0), (4, 2), (4, -2), (4, 4), (4, -4)]
    assert [noll_indices(j) for j in range(1, 16)] == expected
    with pytest.raises(ValueError):
        noll_indices(0)


def test_orthonormal_on_unit_disk():
    rho, theta = polar_grid(513, 512)
    inside = rho <= 1
    basis = zernike_basis(21, rho=rho, theta=theta)[:, inside]
    gram = basis @ basis.T / inside.sum()
    np.testing.assert_allclose(gram, np.eye(21), atol=0.02)


def test_known_modes():
    rho, theta = polar_grid(65)
    np.testing.assert_allclose(zernike(4, rho, theta), np.where(rho <= 1, np.sqrt(3) * (2 * rho**2 - 1), 0))
    np.testing.assert_allclose(zernike(2, rho, theta), np.where(rho <= 1, 2 * rho * np.cos(theta), 0))
    assert zernike(11, rho, theta)[rho > 1].max() == 0


def test_matches_poppy():
    poppy = pytest.importorskip("poppy.zernike")
    np.testing.assert_allclose(zernike_basis(28, 64), poppy.zernike_basis(28, 64, outside=0.0), atol=1e-12)
    rho, theta = polar_grid(96, 80)
    np.testing.assert_allclose(zernike_basis(15, rho=rho, theta=theta),
                               poppy.zernike_basis(15, rho=rho, theta=theta, outside=0.0), atol=1e-12)


def test_annular_pupil():
    rho, _ = polar_grid(129, 128)
    full, ring = annular_pupil(rho), annular_pupil(rho, 0.3)
    assert ring.sum() / full.sum() == pytest.approx(1 - 0.3**2, rel=0.02)
    with pytest.raises(ValueError):
        annular_pupil(rho, 1.0)


def test_psf_from_phase_airy_and_marechal():
    n, d = 512, 64                                   # 8 pixels par λ/D
    rho, theta = polar_grid(n, d)
    mask = annular_pupil(rho)
    psf0 = psf_from_phase(np.zeros((n, n)), mask)
    assert psf0.sum() == pytest.approx(1.0)
    assert np.unravel_index(psf0.argmax(), psf0.shape) == (n // 2, n // 2)
    # même tache d'Airy que la formule analytique, centrée en N//2
    crop = psf0[n // 2 - 64: n // 2 + 65, n // 2 - 64: n // 2 + 65]
    ref = airy_psf((129, 129), 1.0, 1.0, 1 / 8)
    _, ee, = encircled_energy(crop, radii=np.array([1.22 * 8]))
    _, ee_ref = encircled_energy(ref, radii=np.array([1.22 * 8]))
    assert ee[0] == pytest.approx(ee_ref[0], abs=0.005)
    assert np.abs(crop / crop.max() - ref / ref.max()).max() < 0.01
    # Maréchal : Strehl ≈ exp(−(2π·w)²) pour une défocalisation de w = 0.05 onde RMS
    basis = zernike_basis(4, rho=rho, theta=theta)
    phase = phase_from_coefficients(np.array([0, 0, 0, 2 * np.pi * 0.05]), basis, mask)
    strehl = psf_from_phase(phase, mask).max() / psf0.max()
    assert strehl == pytest.approx(np.exp(-(2 * np.pi * 0.05) ** 2), abs=0.01)
