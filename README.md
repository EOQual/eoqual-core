<p align="center">
  <img src="resources/eoqual_rounded.png" alt="EOQual" width="280">
</p>

# eoqual-core

📖 **Documentation en ligne : <https://eoqual.github.io/eoqual-core/>** — documents techniques, notes de version et référence de l'API.

Briques numériques communes aux modules EOQual : transformée de Fourier
d'image sans artefacts de bord, chaîne ESF → LSF → MTF, motifs de Bayer,
PSF (Strehl, énergie encerclée), pupille et polynômes de Zernike, détrend,
découpage en tuiles.

Voir **[référence technique](docs/technique/reference.md)** pour le
principe et les limites de chaque brique.

Pour la transformée de Fourier d'image, une note détaillée
([note sur la TF d'image](docs/technique/tf-image.md)) et un notebook
d'illustrations ([examples/TF_image_demo.ipynb](examples/TF_image_demo.ipynb) ;
nécessite matplotlib et eoqual-metrics pour la partie indice de netteté)
complètent la référence technique.

## Sommaire

1. [Installation](#installation)
2. [Contenu](#contenu)
3. [Règles](#règles)
4. [Utilisateurs](#utilisateurs)
5. [Licence](#licence)

---

## Installation

```bash
pip install git+https://github.com/EOQual/eoqual-core.git
```

Dépendances : numpy et scipy, rien d'autre.

## Contenu

Les modules sont classés en sous-paquets (`optics`, `fourier`,
`estimation`, `sensor`, `image`) et s'importent par leur chemin complet.

| Module | Fonctions | Usage typique |
|---|---|---|
| `eoqual.core.optics.pupil` | `NOLL_NAMES`, `polar_grid`, `pupil_mask`, `annular_pupil` (obsolète), `noll_indices`, `zernike_radial`, `zernike`, `zernike_basis`, `orthonormalize`, `phase_from_coefficients`, `psf_from_phase` | Front d'onde en polynômes de Zernike (Noll), pupille de télescope (obturation, araignées), base orthonormée sur pupille réelle (Gram-Schmidt), PSF de diffraction d'une pupille aberrée |
| `eoqual.core.optics.psf` | `airy_psf`, `airy_radius_px`, `annular_airy`, `integrated_profile`, `supersampled_coverage`, `strehl_ratio`, `radial_profile`, `encircled_energy`, `mtf_from_psf` | PSF de synthèse (Airy pleine ou annulaire, profils intégrés sur le pixel), couverture sous-pixel d'une forme géométrique, qualité et FTM d'une PSF mesurée |
| `eoqual.core.optics.mtf` | `diffraction_mtf`, `pixel_mtf`, `motion_mtf`, `gaussian_mtf`, `jitter_mtf`, `disk_mtf`, `gaussian_sigma_for_mtf`, `cutoff_frequency`, `q_parameter`, `nonoptical_otf` | FTM analytiques des contributeurs (budget, vérité terrain, FTM cible), FTO 2D du flou hors optique sur une grille FFT |
| `eoqual.core.optics.wavefront` | `wavefront_to_phase`, `phase_to_wavefront`, `focal_shift_to_defocus`, `defocus_to_focal_shift`, `defocus_to_pv`, `pv_to_defocus`, `marechal_strehl`, `rms_from_strehl`, `wavefront_rms` | Conversions phase ↔ front d'onde, défocalisation (Δz, a₄, PV), Maréchal, écart RMS sur pupille réelle |
| `eoqual.core.fourier.transform` | `perdecomp`, `translate`, `dequantize`, `frequencies`, `spectrum`, `boundary_jump` | Spectre sans « croix » de bord, translation sous-pixel, prétraitement des indices de phase |
| `eoqual.core.fourier.kernel` | `psf2otf`, `convolve_circular` | Fonction de transfert d'un noyau sur une grille FFT, flou synthétique |
| `eoqual.core.estimation.edge` | `bin_profile`, `esf_to_lsf`, `lsf_to_mtf`, `derivative_correction`, `pixel_aperture_correction`, `mtf_at`, `frequency_at`, `fwhm`, `rer` | MTF par bord (mire ou arête naturelle) une fois le profil projeté |
| `eoqual.core.estimation.noise` | `estimate_noise_sigma`, `finest_diagonal_detail` | Écart-type d'un bruit blanc (Donoho & Johnstone) |
| `eoqual.core.sensor.bayer` | `BAYER_PATTERNS`, `BAYER_SAMPLING_FACTOR`, `bayer_offsets`, `bayer_masks`, `extract_bayer_planes` | Mosaïques RGGB/BGGR/GRBG/GBRG |
| `eoqual.core.image.detrend` | `fit_plane_residual` | Retrait d'un gradient d'éclairement sur zone uniforme |
| `eoqual.core.image.tiling` | `tile_bounds`, `tile_slices`, `grid_slices` | Calcul par tuiles |

```python
from eoqual.core.fourier.transform import perdecomp, spectrum
from eoqual.core.estimation.edge import esf_to_lsf, lsf_to_mtf, frequency_at

p, s = perdecomp(image)                       # composante périodique + lisse
A, fy, fx = spectrum(image)                   # spectre centré, sans croix

lsf = esf_to_lsf(esf, dx=0.25)
f, mtf = lsf_to_mtf(lsf, dx=0.25)
frequency_at(f, mtf, 0.5)                     # MTF50
```

## Règles

Ce paquet est une dépendance des autres modules : il doit rester léger et
stable.

- **numpy et scipy seulement** — pas d'OpenCV, de scikit-image, de torch
  ni de bibliothèque de tracé ;
- **fonctions pures** sur tableaux : pas d'entrées/sorties, de CLI, de
  registre de méthodes ni de journalisation ;
- une brique n'entre ici que si **deux modules au moins** l'utilisent ;
- chaque module est rangé dans le sous-paquet de ce qu'il modélise
  (`optics`, `sensor`) ou de ce qu'il fait (`fourier`, `estimation`,
  `image`) ; un sous-paquet ne réexporte pas les fonctions de ses
  modules ;
- **API stable** : les modules consommateurs fixent une plage de version
  (`eoqual-core = ">=0.1,<0.2"`) ; toute rupture d'API change la version
  mineure tant que la version majeure vaut 0.

Les indicateurs (indice de netteté SI, scores) n'ont pas leur place ici :
ils relèvent d'``eoqual-metrics``, qui peut en revanche s'appuyer sur ces
briques.

## Utilisateurs

| Module | Briques utilisées |
|---|---|
| eoqual-measure | `estimation.edge`, `sensor.bayer`, `image.detrend`, `image.tiling`, `optics.psf`, `fourier.transform` (recentrage sous-pixel) |
| eoqual-metrics | `fourier.transform` (indice SI), `estimation.edge` (AEM, SaSbEM), `image.tiling` |
| eoqual-demosaicing | `sensor.bayer` |
| eoqual-phaseretrieval | `optics.psf` (Airy, Strehl, profil radial, `integrated_profile`, `supersampled_coverage`), `optics.pupil` (grille, pupille, Zernike, PSF de phase) |
| eoqual-deconvolution | `fourier.kernel`, `estimation.noise`, `optics.psf` (`airy_psf`, `airy_radius_px`, `integrated_profile`, `supersampled_coverage`), `fourier.transform` (`perdecomp`, bords), `optics.pupil` (`zernike_basis`, PSF aberrée), `image.tiling` |

Depuis la 0.2.0, `fourier.kernel` reprend des fonctions d'eoqual-measure
(`synthetic.processing`), `estimation.noise` celle d'eoqual-denoising
(`utils.estimate_noise_sigma`) et `optics.psf.integrated_profile` celle
d'eoqual-phaseretrieval (`simulation.star_profiles`) : ces modules,
épinglés sur la 0.1.0, pourront s'y brancher à leur prochaine version.

## Licence

MIT — voir `license.txt` et `THIRD_PARTY_LICENSES.md`.
