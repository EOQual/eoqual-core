"""Tests de eoqual.core.optics.pupil."""
import numpy as np
import pytest

from eoqual.core.optics.psf import airy_psf, encircled_energy
from eoqual.core.optics.pupil import (
    annular_pupil, noll_indices, phase_from_coefficients, polar_grid, psf_from_phase, pupil_mask, zernike,
    zernike_basis,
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


def test_annular_pupil_obsolete():
    rho, _ = polar_grid(129, 128)
    with pytest.warns(DeprecationWarning):
        full, ring = annular_pupil(rho), annular_pupil(rho, 0.3)
    assert ring.sum() / full.sum() == pytest.approx(1 - 0.3**2, rel=0.02)
    with pytest.raises(ValueError), pytest.warns(DeprecationWarning):
        annular_pupil(rho, 1.0)


def test_psf_from_phase_airy_and_marechal():
    n, d = 512, 64                                   # 8 pixels par λ/D
    rho, theta = polar_grid(n, d)
    mask = pupil_mask((n, n), d // 2, supersample=1)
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


def _arms_on_ring(mask, radius, frac=0.7):
    th = np.linspace(0, 2 * np.pi, 7200, endpoint=False)
    c = mask.shape[0] // 2
    y = np.round(c + frac * radius * np.sin(th)).astype(int)
    x = np.round(c + frac * radius * np.cos(th)).astype(int)
    blocked = mask[y, x] < 0.5
    return int(np.sum(blocked & ~np.roll(blocked, 1)))


@pytest.mark.parametrize("n", [3, 4, 6])
def test_pupil_mask_nombre_de_bras_et_surface(n):
    from eoqual.core.optics.pupil import pupil_mask

    radius, eps, width = 120.0, 0.3, 0.02
    m = pupil_mask((256, 256), radius, obscuration=eps, spiders=n, spider_width=width)
    # demi-droites : n bras, pas 2n
    assert _arms_on_ring(m, radius) == n
    # surface : anneau moins n rectangles de largeur width·D sur R(1 − ε)
    expected = np.pi * radius**2 * (1 - eps**2) - n * width * 2 * radius * radius * (1 - eps)
    assert m.sum() == pytest.approx(expected, rel=2e-3)


def test_pupil_mask_sans_bras_et_symetries():
    from eoqual.core.optics.pupil import pupil_mask

    plain = pupil_mask((128, 128), 60.0, obscuration=0.25)
    # anneau anti-crénelé : surface de l'anneau continu
    assert plain.sum() == pytest.approx(np.pi * 60.0**2 * (1 - 0.25**2), rel=1e-3)
    # binaire avec supersample = 1 : même masque que annular_pupil sur polar_grid (rayon entier)
    rho, _ = polar_grid(128, 120)
    with pytest.warns(DeprecationWarning):
        np.testing.assert_array_equal(pupil_mask((128, 128), 60.0, obscuration=0.25, supersample=1),
                                      annular_pupil(rho, 0.25))
    # centrosymétrie autour de N // 2 : vraie pour 4 bras, fausse pour 3
    four = pupil_mask((129, 129), 60.0, obscuration=0.3, spiders=4, spider_width=0.03)
    np.testing.assert_allclose(four, four[::-1, ::-1], atol=1e-12)
    three = pupil_mask((129, 129), 60.0, obscuration=0.3, spiders=3, spider_width=0.03)
    assert np.abs(three - three[::-1, ::-1]).max() > 0.5
    with pytest.raises(ValueError):
        pupil_mask((16, 16), 0.0)
    with pytest.raises(ValueError):
        pupil_mask((16, 16), 8.0, obscuration=1.0)


def test_pupil_mask_bras_anti_crenneles_contour_binaire():
    from eoqual.core.optics.pupil import pupil_mask

    kw = dict(obscuration=0.3, spiders=4, spider_width=0.02)
    m = pupil_mask((128, 128), 60.0, supersample=1, spider_supersample=8, **kw)
    contour = pupil_mask((128, 128), 60.0, obscuration=0.3, supersample=1)
    # hors des bras, contour binaire inchangé ; sur les bras, transmission graduée
    arms = pupil_mask((128, 128), 60.0, supersample=8, **kw) < pupil_mask((128, 128), 60.0, obscuration=0.3,
                                                                       supersample=8)
    np.testing.assert_array_equal(m[~arms], contour[~arms])
    assert np.any((m > 0) & (m < 1))
    assert set(np.unique(contour)) <= {0.0, 1.0}
    # même spider_supersample que supersample : évaluation conjointe, identique au défaut
    np.testing.assert_array_equal(pupil_mask((64, 64), 30.0, supersample=4, spider_supersample=4, **kw),
                                  pupil_mask((64, 64), 30.0, **kw))


def test_phase_from_coefficients_phase_entiere_sur_un_bord_anti_crenele():
    from eoqual.core.optics.pupil import phase_from_coefficients, pupil_mask, zernike_basis

    n, d = 96, 48
    c = n // 2
    soft = pupil_mask((n, n), d / 2, center=(c, c), obscuration=0.3, supersample=4)
    yy, xx = np.indices((n, n)) - c
    basis = zernike_basis(6, rho=np.hypot(yy, xx) / (d / 2), theta=np.arctan2(yy, xx))
    coeffs = np.array([0.0, 0.0, 0.0, 0.7, -0.3, 0.2])
    phase = phase_from_coefficients(coeffs, basis, soft)
    full = np.tensordot(coeffs, basis, axes=(0, 0))
    edge = (soft > 0) & (soft < 1)
    assert edge.any()
    np.testing.assert_array_equal(phase[soft > 0], full[soft > 0])      # phase entière, bords compris
    np.testing.assert_array_equal(phase[soft == 0], 0.0)
    binary = (soft > 0.5).astype(float)                                  # masque binaire : inchangé
    np.testing.assert_array_equal(phase_from_coefficients(coeffs, basis, binary), full * binary)
