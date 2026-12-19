"""Tests de eoqual.core.optics.psf, tiling et detrend."""
import numpy as np
import pytest

from eoqual.core.image.detrend import fit_plane_residual
from eoqual.core.optics.psf import airy_psf, encircled_energy, radial_profile, strehl_ratio, supersampled_coverage
from eoqual.core.image.tiling import grid_slices, tile_bounds, tile_slices

WAVELENGTH, DIAMETER = 0.5e-6, 0.1
LAMBDA_OVER_D = WAVELENGTH / DIAMETER


@pytest.fixture(scope="module")
def airy():
    # 8 pixels par lambda/D : PSF bien échantillonnée
    return airy_psf((257, 257), WAVELENGTH, DIAMETER, LAMBDA_OVER_D / 8)


def test_airy_normalised_and_strehl(airy):
    assert airy.sum() == pytest.approx(1.0)
    assert strehl_ratio(airy, airy) == pytest.approx(1.0)
    with pytest.warns(UserWarning):
        strehl_ratio(airy * 2, airy)


def test_encircled_energy_first_dark_ring(airy):
    # Premier anneau noir à 1.22 lambda/D : EE ~ 0.838 (Born & Wolf)
    radii, ee = encircled_energy(airy, radii=np.array([1.22 * 8]))
    assert ee[0] == pytest.approx(0.838, abs=0.01)
    radii, ee = encircled_energy(airy)
    assert np.all(np.diff(ee) >= 0) and ee[-1] <= 1.0 + 1e-12


def test_radial_profile_peak_at_center(airy):
    prof = radial_profile(airy)
    assert np.argmax(prof) == 0


def test_tiling():
    assert tile_bounds(10, 20) == [(0, 10)]
    bounds = tile_bounds(100, 32, overlap=0.25)
    assert bounds[0] == (0, 32) and bounds[-1] == (68, 100)
    assert len(tile_slices((100, 50), 32, 0.25)) == len(bounds) * len(tile_bounds(50, 32, 0.25))
    grid = grid_slices((90, 60), 3)
    assert len(grid) == 9 and grid[-1] == (slice(60, 90), slice(40, 60))


def test_detrend_removes_plane():
    yy, xx = np.mgrid[0:8, 0:8]
    values = (3 * xx - 2 * yy + 5).ravel().astype(float)
    coords = np.column_stack([xx.ravel(), yy.ravel()]).astype(float)
    assert np.allclose(fit_plane_residual(values, coords), 0)


def _disk(radius):
    return lambda y, x: (x**2 + y**2 <= radius**2).astype(float)


def test_supersampled_coverage_disk_area_converges_to_analytic_value():
    # Aire d'un disque : pi*r^2 (Monte-Carlo géométrique exact, pas une
    # valeur de référence figée) ; l'erreur doit décroître avec supersample.
    n, radius = 65, 20.0
    center = ((n - 1) / 2.0, (n - 1) / 2.0)
    expected = np.pi * radius**2
    err_coarse = abs(supersampled_coverage(_disk(radius), (n, n), center, supersample=1).sum() - expected)
    err_fine = abs(supersampled_coverage(_disk(radius), (n, n), center, supersample=16).sum() - expected)
    assert err_fine < err_coarse
    assert err_fine / expected < 0.001


def test_supersampled_coverage_produces_graded_edge_pixels():
    # Au bord du disque, un pixel traversé doit recevoir une valeur
    # intermédiaire (pas seulement 0 ou 1) dès supersample > 1 — c'est
    # tout l'intérêt par rapport à un seuillage binaire (cf. §10 de
    # docs/technique/reference.md d'eoqual-phaseretrieval).
    n, radius = 41, 12.0
    center = ((n - 1) / 2.0, (n - 1) / 2.0)
    coarse = supersampled_coverage(_disk(radius), (n, n), center, supersample=1)
    fine = supersampled_coverage(_disk(radius), (n, n), center, supersample=16)
    assert set(np.unique(coarse)) <= {0.0, 1.0}
    assert np.any((fine > 0.0) & (fine < 1.0))


def test_supersampled_coverage_supersample_one_matches_direct_evaluation():
    n, radius = 17, 5.0
    center = (n // 2, n // 2)
    direct = _disk(radius)(*(np.indices((n, n)) - n // 2))
    assert np.array_equal(supersampled_coverage(_disk(radius), (n, n), center, supersample=1), direct)


def test_annular_airy_contre_psf_de_pupille():
    from eoqual.core.optics.mtf import diffraction_mtf
    from eoqual.core.optics.psf import AIRY_FIRST_ZERO, annular_airy, mtf_from_psf
    from eoqual.core.optics.pupil import annular_pupil, polar_grid, psf_from_phase

    npix, d_px = 512, 128                       # λ/D = 4 px
    rho, _ = polar_grid(npix, d_px)
    r = np.arange(0, 25.0)
    for eps in (0.0, 0.4):
        mask = annular_pupil(rho, eps)
        psf = psf_from_phase(np.zeros_like(mask), mask)
        cut = psf[npix // 2, npix // 2:npix // 2 + 25] / psf[npix // 2, npix // 2]
        model = annular_airy(r, AIRY_FIRST_ZERO * npix / d_px, eps)
        np.testing.assert_allclose(cut, model, atol=5e-3)
        # FTM de la même PSF : diffraction_mtf de coupure D_px / N.
        mtf = mtf_from_psf(psf)[npix // 2, npix // 2:]
        f = np.arange(mtf.size) / npix
        np.testing.assert_allclose(mtf, diffraction_mtf(f, d_px / npix, eps), atol=3e-3)
    assert annular_airy(np.array([0.0]), 2.0)[0] == pytest.approx(1.0)
    assert annular_airy(np.array([2.0]), 2.0)[0] < 1e-12
    with pytest.raises(ValueError):
        annular_airy(r, 2.0, 1.0)
