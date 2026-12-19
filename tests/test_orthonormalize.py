"""Tests de la base orthonormée sur pupille réelle et des noms de Noll."""
import numpy as np
import pytest
from scipy.linalg import solve_triangular

from eoqual.core.optics.pupil import (
    NOLL_NAMES, noll_indices, orthonormalize, polar_grid, pupil_mask, zernike_basis,
)
from eoqual.core.optics.wavefront import wavefront_rms


def test_noms_de_noll_coherents_avec_les_indices():
    # Cosinus (m > 0) : axe x ; sinus (m < 0) : axe y ou 45°.
    for j, name in NOLL_NAMES.items():
        n, m = noll_indices(j)
        if name.endswith("_x") or name == "astig_0":
            assert m > 0, name
        if name.endswith("_y") or name == "astig_45":
            assert m < 0, name
        if name in ("piston", "defocus", "spherical"):
            assert m == 0, name
    assert noll_indices(11) == (4, 0)


def _grid(obscuration, nterms=15, npix=257):
    rho, theta = polar_grid(npix, npix - 1)
    mask = pupil_mask((npix, npix), (npix - 1) // 2, obscuration=obscuration, supersample=1)
    return zernike_basis(nterms, rho=rho, theta=theta), mask


def test_disque_plein_quasi_identite():
    basis, mask = _grid(0.0)
    res = orthonormalize(basis, mask)
    np.testing.assert_allclose(res.r, np.eye(15), atol=0.02)
    np.testing.assert_array_equal(res.kept, np.arange(15))


@pytest.mark.parametrize("eps", [0.3, 0.5])
def test_pupille_annulaire_orthonormee(eps):
    basis, mask = _grid(eps)
    res = orthonormalize(basis, mask)
    inside = mask > 0
    m = res.modes[:, inside]
    np.testing.assert_allclose(m @ m.T / inside.sum(), np.eye(15), atol=1e-12)
    np.testing.assert_allclose(res.r, np.triu(res.r), atol=0)
    # Reconstruction exacte de la base de départ restreinte au masque.
    np.testing.assert_allclose(np.tensordot(res.r.T, res.modes, axes=(1, 0)), basis * inside, atol=1e-10)
    # Défocalisation annulaire de Mahajan (1981) : √3 (2ρ² − 1 − ε²) / (1 − ε²).
    rho, _ = polar_grid(257, 256)
    expected = np.sqrt(3) * (2 * rho**2 - 1 - eps**2) / (1 - eps**2)
    np.testing.assert_allclose(res.modes[3][inside], expected[inside], atol=0.01)


def test_rms_vrai_par_les_coefficients():
    basis, mask = _grid(0.4)
    res = orthonormalize(basis, mask)
    a = np.zeros(15)
    a[[3, 5, 7, 10]] = [0.1, -0.04, 0.03, 0.05]
    w = np.tensordot(a, basis, axes=(0, 0))
    c = res.r @ a
    assert np.linalg.norm(c[1:]) == pytest.approx(wavefront_rms(w, mask), rel=1e-10)
    # Retour aux coefficients de Noll.
    np.testing.assert_allclose(solve_triangular(res.r, c), a, atol=1e-12)


def test_masque_anti_crenele():
    basis, mask = _grid(0.3)
    soft = mask * 0.5 + 0.25 * (mask > 0)
    res = orthonormalize(basis, soft)
    w = soft / soft.sum()
    gram = np.einsum("iyx,jyx,yx->ij", res.modes, res.modes, w)
    np.testing.assert_allclose(gram, np.eye(15), atol=1e-12)


def test_mode_dependant():
    basis, mask = _grid(0.3, nterms=6)
    doubled = np.concatenate([basis, basis[3:4]])
    with pytest.raises(ValueError):
        orthonormalize(doubled, mask)
    res = orthonormalize(doubled, mask, drop_dependent=True)
    np.testing.assert_array_equal(res.kept, np.arange(6))
    assert res.modes.shape[0] == 6 and res.r.shape == (6, 7)
    np.testing.assert_allclose(res.r[:, 6], res.r[:, 3], atol=1e-12)
    with pytest.raises(ValueError):
        orthonormalize(basis, np.zeros_like(mask))
