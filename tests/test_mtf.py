"""FTM analytiques : formules fermées comparées à des calculs numériques."""

import numpy as np
import pytest

from eoqual.core.optics import mtf


def _numeric_mtf_2d(psf):
    """FTM numérique (module de la TFD, normalisée à 1)."""
    otf = np.abs(np.fft.fft2(np.fft.ifftshift(psf)))
    return otf / otf[0, 0]


def test_q_and_cutoff():
    """Q = λN/p et coupure = 1/Q."""
    assert mtf.q_parameter(0.65e-6, 10.0, 6.5e-6) == pytest.approx(1.0)
    assert mtf.cutoff_frequency(0.5e-6, 8.0, 2e-6) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        mtf.q_parameter(0.0, 10.0, 6.5e-6)


@pytest.mark.parametrize("eps", [0.0, 0.3, 0.5])
def test_diffraction_matches_pupil_autocorrelation(eps):
    """FTM de diffraction = autocorrélation de la pupille (annulaire ou non), par FFT."""
    n, radius = 1024, 128.0
    y, x = np.indices((n, n)) - n // 2
    r = np.hypot(y, x)
    pupil = ((r <= radius) & (r >= eps * radius)).astype(float)
    psf = np.abs(np.fft.fft2(pupil)) ** 2
    psf = np.fft.fftshift(psf)
    numeric = _numeric_mtf_2d(psf)[0, : n // 2]
    # Coupure : décalage de pupille = diamètre, soit 2 R / n cycles/échantillon.
    f = np.arange(n // 2) / n
    analytic = mtf.diffraction_mtf(f, cutoff=2 * radius / n, obstruction=eps)
    assert np.max(np.abs(numeric - analytic)) < 5e-3


def test_diffraction_reference_values():
    """Valeurs remarquables : 1 à f = 0, 0 à la coupure, forme de Goodman."""
    f = np.array([0.0, 0.25, 0.5, 0.7])
    out = mtf.diffraction_mtf(f, cutoff=0.5)
    nu = 0.5
    assert out[0] == pytest.approx(1.0)
    assert out[1] == pytest.approx((2 / np.pi) * (np.arccos(nu) - nu * np.sqrt(1 - nu**2)))
    assert out[2] == pytest.approx(0.0, abs=1e-12)
    assert out[3] == 0.0
    # L'obstruction abaisse les moyennes fréquences, garde 1 à f = 0.
    obs = mtf.diffraction_mtf(f, cutoff=0.5, obstruction=0.4)
    assert obs[0] == pytest.approx(1.0)
    assert obs[1] < out[1]


def test_pixel_and_motion():
    """Pixel : 2/π au Nyquist, signe négatif au-delà de 1 cycle/px ; filé d'un pixel = pixel."""
    assert mtf.pixel_mtf(0.5) == pytest.approx(2 / np.pi)
    assert mtf.pixel_mtf(1.5, signed=True) < 0 < mtf.pixel_mtf(1.5)
    f = np.linspace(0, 1, 11)
    np.testing.assert_allclose(mtf.motion_mtf(f, 1.0), mtf.pixel_mtf(f))
    np.testing.assert_allclose(mtf.motion_mtf(f, 0.0), 1.0)


def test_motion_matches_box_blur():
    """Filé de 4 px = TFD d'une boîte de 4 échantillons (sur grille fine)."""
    n, k, length = 4096, 16, 4.0  # k sous-échantillons par pixel
    box = np.zeros(n)
    box[: int(length * k)] = 1.0
    numeric = np.abs(np.fft.rfft(box))
    numeric /= numeric[0]
    f = np.fft.rfftfreq(n, d=1 / k)  # cycles/pixel
    sel = f <= 0.5
    np.testing.assert_allclose(numeric[sel], mtf.motion_mtf(f[sel], length), atol=1e-3)


def test_gaussian_and_jitter():
    """Gaussienne : formule, inverse, gigue identique."""
    f = np.linspace(0, 0.5, 6)
    np.testing.assert_allclose(mtf.gaussian_mtf(f, 0.8), np.exp(-2 * np.pi**2 * 0.64 * f**2))
    np.testing.assert_allclose(mtf.jitter_mtf(f, 0.8), mtf.gaussian_mtf(f, 0.8))
    sigma = mtf.gaussian_sigma_for_mtf(0.3, 0.5)
    assert mtf.gaussian_mtf(0.5, sigma) == pytest.approx(0.3)


def test_disk_matches_numeric():
    """Disque uniforme de rayon 6 px, échantillonné finement, comparé à 2 J1(x)/x."""
    n, k, radius = 1024, 8, 6.0
    y, x = (np.indices((n, n)) - n // 2) / k
    disk = (np.hypot(y, x) <= radius).astype(float)
    numeric = _numeric_mtf_2d(disk)[0, : n // 2]
    f = np.arange(n // 2) * k / n
    sel = f <= 0.5
    np.testing.assert_allclose(numeric[sel], mtf.disk_mtf(f[sel], radius), atol=1e-2)
    # Premier zéro à 0,610 / R.
    assert mtf.disk_mtf(0.6098 / radius, radius) == pytest.approx(0.0, abs=1e-3)


def test_array_parameters_broadcast():
    """Longueurs en tableau (tirages Monte-Carlo) diffusées contre f ; filé signé."""
    f = np.array([0.1, 0.25, 0.5])
    blur = np.array([[-1.5], [0.0], [2.0]])
    out = mtf.motion_mtf(f, blur)
    assert out.shape == (3, 3)
    np.testing.assert_allclose(out[0], mtf.motion_mtf(f, 1.5))
    np.testing.assert_allclose(out[1], 1.0)
    sig = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(mtf.jitter_mtf(0.5, sig), np.exp(-2 * np.pi**2 * sig**2 * 0.25))
    assert mtf.disk_mtf(f, np.array([[1.0], [2.0]])).shape == (2, 3)
    with pytest.raises(ValueError):
        mtf.gaussian_mtf(f, np.array([0.5, -0.1, 0.2]))


def test_shapes_and_errors():
    """Scalaire → scalaire 0-d, tableau 2D conservé, paramètres invalides refusés."""
    assert np.ndim(mtf.diffraction_mtf(0.1, 0.5, 0.3)) == 0
    assert mtf.diffraction_mtf(np.zeros((3, 4)), 0.5, 0.3).shape == (3, 4)
    for call in (
        lambda: mtf.diffraction_mtf(0.1, 0.0),
        lambda: mtf.diffraction_mtf(0.1, 0.5, 1.0),
        lambda: mtf.pixel_mtf(0.1, 0.0),
        lambda: mtf.gaussian_sigma_for_mtf(0.0, 0.5),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("npix,aperture,eps", [(512, 128, 0.0), (512, 128, 0.35), (256, 128, 0.2)])
def test_chain_pupil_psf_otf_matches_diffraction_mtf(npix, aperture, eps):
    """Pupille → PSF (pupil.psf_from_phase) → OTF (kernel.psf2otf) = diffraction_mtf, coupure D_px / N."""
    from eoqual.core.fourier.kernel import psf2otf
    from eoqual.core.optics import pupil

    mask = pupil.pupil_mask((npix, npix), aperture // 2, obscuration=eps, supersample=1)
    h = pupil.psf_from_phase(np.zeros((npix, npix)), mask)
    otf = np.abs(psf2otf(h, (npix, npix)))[0, : npix // 2]
    f = np.arange(npix // 2) / npix
    assert np.max(np.abs(otf - mtf.diffraction_mtf(f, cutoff=aperture / npix, obstruction=eps))) < 2e-3


def test_nonoptical_otf_grille_fft():
    n, o = 48, 3
    fy = np.fft.fftfreq(n)[:, None] * o
    fx = np.fft.fftfreq(n)[None, :] * o
    np.testing.assert_array_equal(mtf.nonoptical_otf(n, o), np.ones((n, n)))
    otf = mtf.nonoptical_otf(n, o, jitter_sigma=0.3, diffusion_sigma=0.2, smear_length=0.7, smear_angle=0.4)
    ref = (np.exp(-2 * np.pi**2 * (0.3**2 + 0.2**2) * (fx**2 + fy**2))
           * np.sinc(0.7 * (fx * np.cos(0.4) + fy * np.sin(0.4))))
    np.testing.assert_allclose(otf, ref, rtol=1e-13, atol=1e-15)
    assert otf[0, 0] == 1.0
    # filé selon les colonnes : invariant le long des lignes de fréquence fx = 0
    s = mtf.nonoptical_otf(n, o, smear_length=1.5)
    np.testing.assert_array_equal(s[:, 0], 1.0)
    # grille impaire : FTO hermitienne, la PSF filtrée reste réelle et de somme 1
    # (grille paire : la ligne de Nyquist n'a pas de fréquence opposée, un filé oblique n'y est pas pair)
    m = 47
    h = np.zeros((m, m)); h[0, 0] = 1.0
    k = np.fft.ifft2(np.fft.fft2(h) * mtf.nonoptical_otf(m, o, jitter_sigma=0.3, smear_length=0.7, smear_angle=0.4))
    assert np.abs(k.imag).max() < 1e-15 and abs(k.real.sum() - 1) < 1e-12
    for bad in (dict(jitter_sigma=-0.1), dict(smear_length=-1), dict(diffusion_sigma=-0.2)):
        with pytest.raises(ValueError):
            mtf.nonoptical_otf(n, o, **bad)
    with pytest.raises(ValueError):
        mtf.nonoptical_otf(0)
