# Change Log

## Version History

0.9.0 (2026-12-21)

:   -   `optics.mtf.nonoptical_otf` : FTO 2D du flou hors optique
        (gigue, diffusion, filé orienté) sur la grille de fréquences d'une
        FFT, éventuellement plus fine que le pixel. Noyau commun du calcul
        de PSF d'instrument d'eoqual-deconvolution et du modèle
        d'instrument d'eoqual-phaseretrieval.
    -   Correction : `optics.pupil.phase_from_coefficients` restreint
        la phase au support `mask > 0` sans la pondérer par la
        transmission. Sur un masque anti-crénelé, les pixels de bord
        recevaient `t · φ` au lieu de `φ` : pour une pupille de 48 pixels
        et une défocalisation de 0,1 onde, la PSF s'écartait de 1,5 % de
        celle d'un calcul exact au bord (0,8 % à 96 pixels). Masques
        binaires : inchangé au bit près.

0.8.0 (2026-12-19)

:   -   `optics.pupil.pupil_mask` : transmission d'une pupille de
        télescope (disque de rayon réel, obturation centrale, bras
        d'araignée en demi-droites issues du centre, largeur en fraction
        du diamètre), bords anti-crénelés par couverture sous-pixel.
        `spider_supersample` : bras anti-crénelés à part d'un contour
        binaire. Générateur unique de pupille d'EOQual
        (`eoqual.deconvolution.psf.optical_psf`,
        `eoqual.phaseretrieval.pupil.PupilGenerator`,
        `eoqual.measure.synthetic.SyntheticPSF`).
    -   `optics.pupil.annular_pupil` obsolète (`DeprecationWarning`) :
        `pupil_mask(..., supersample=1)` donne le même masque.

0.7.0 (2026-12-19)

:   -   `optics.wavefront` (nouveau module) : formules de passage du front
        d'onde, indépendantes de l'unité — `wavefront_to_phase`,
        `phase_to_wavefront` ; `focal_shift_to_defocus`,
        `defocus_to_focal_shift` (`a₄ = Δz / (16√3 N²)`) ;
        `defocus_to_pv`, `pv_to_defocus` (`PV = 2√3 a₄`) ;
        `marechal_strehl`, `rms_from_strehl` ; `wavefront_rms`, écart RMS
        juste sur toute pupille. Regroupe les conversions réécrites dans
        eoqual-phaseretrieval (`rad_to_nm`, `defocus`,
        `wfe_rms_from_strehl`), eoqual-deconvolution
        (`defocus_to_zernike`) et eoqual-measure (`strehl_marechal`).
    -   `optics.pupil.orthonormalize` : base orthonormée sur une pupille
        réelle (Gram-Schmidt modifié, masque binaire ou anti-crénelé),
        avec la matrice de passage triangulaire vers les coefficients de
        Noll ; donne l'écart RMS vrai sur pupille obstruée. Reprend
        `ZernikeGramSchmidt` d'eoqual-phaseretrieval.
    -   `optics.pupil.NOLL_NAMES` : noms usuels des modes 1 à 11
        (reprend `ZERNIKE_NAMES` d'eoqual-deconvolution, complété du
        piston et des basculements).
    -   `optics.psf.annular_airy` (reprise d'eoqual-deconvolution) et
        `optics.psf.mtf_from_psf` (reprise de `compute_mtf`
        d'eoqual-phaseretrieval).

0.6.0 (2026-12-19)

:   -   **Rupture d'API** : modules classés en sous-paquets.
        `optics` (`pupil`, `psf`, `mtf`), `fourier` (`transform`, ex
        `fourier` ; `kernel`), `estimation` (`edge`, `noise`), `sensor`
        (`bayer`), `image` (`detrend`, `tiling`). Fonctions inchangées,
        seul le chemin d'import change, sans alias vers les anciens
        chemins :

        | Avant | Après |
        |---|---|
        | `eoqual.core.pupil` | `eoqual.core.optics.pupil` |
        | `eoqual.core.psf` | `eoqual.core.optics.psf` |
        | `eoqual.core.fourier` | `eoqual.core.fourier.transform` |
        | `eoqual.core.kernel` | `eoqual.core.fourier.kernel` |
        | `eoqual.core.edge` | `eoqual.core.estimation.edge` |
        | `eoqual.core.noise` | `eoqual.core.estimation.noise` |
        | `eoqual.core.bayer` | `eoqual.core.sensor.bayer` |
        | `eoqual.core.detrend` | `eoqual.core.image.detrend` |
        | `eoqual.core.tiling` | `eoqual.core.image.tiling` |

    -   `optics.mtf` (nouveau module) : FTM analytiques — `diffraction_mtf`
        (pupille circulaire, avec obstruction centrale d'après O'Neill
        1956), `pixel_mtf`, `motion_mtf` (filé), `gaussian_mtf`,
        `jitter_mtf`, `disk_mtf` (défocalisation géométrique),
        `gaussian_sigma_for_mtf`, `cutoff_frequency`, `q_parameter`.
        Regroupe les formules dupliquées dans eoqual-measure
        (`quality.pixel_otf`, `diffraction_otf`, `q_parameter`,
        `budget.models.motion_mtf`, `jitter_mtf`) et eoqual-resampling
        (`mtf.pixel_mtf`, `diffraction_mtf`, `gaussian_mtf`), dont elles
        reproduisent les valeurs à 3e-16 près.
    -   Référence technique réorganisée par sous-paquet : tableau des
        fonctions, conventions de centre et de grille de chaque brique,
        passages entre pupille, PSF et FTM (avec test de la chaîne
        `polar_grid` → `psf_from_phase` → `psf2otf` contre
        `diffraction_mtf`), sections `fourier.kernel` et
        `estimation.noise`.
    -   Documentation réorganisée : documents techniques dans
        `docs/technique/`, publiés avec l'API et les notes de version
        par Sphinx et MyST (`docs/`). Les documents décrivent l'état
        présent ; ce qui change d'une version à l'autre est dans ce
        fichier, et les variantes de méthode écartées sont décrites au
        présent dans les documents.

0.5.0 (2026-11-08)

:   -   `pupil` (nouveau module) : `polar_grid`, `annular_pupil`,
        `noll_indices`, `zernike_radial`, `zernike`, `zernike_basis`,
        `phase_from_coefficients`, `psf_from_phase` — grille polaire,
        pupille annulaire, polynômes de Zernike (indexation et
        normalisation de Noll 1976) et PSF de Fraunhofer d'une phase de
        pupille. Repris d'eoqual-phaseretrieval (`optics`, `pupil`) pour
        être partagés avec eoqual-deconvolution (PSF paramétrique de la
        déconvolution aveugle contrainte par l'optique). La base de
        Zernike est écrite ici à partir de Noll (1976), sans poppy (règle
        « numpy et scipy seulement ») ; identique à
        `poppy.zernike.zernike_basis` à 1e-15 près (test).

0.4.0 (2026-11-02)

:   -   `psf.supersampled_coverage` : fraction de couverture sous-pixel
        d'une forme géométrique (grille `supersample` fois plus fine,
        moyenne par bloc), généralisée depuis `_supersampled`
        d'eoqual-deconvolution (`psf.disk_psf`, `psf.motion_psf`) ;
        utilisée aussi par eoqual-phaseretrieval
        (`pupil.PupilGenerator.with_spiders`) pour adoucir les bras
        d'araignée d'une pupille générée analytiquement — mesuré jusqu'à
        2 % d'écart de PSF / 1,5 % de Strehl purement dus à l'alignement
        sous-pixel de la grille sans ce traitement, réduit à 0,2 % avec
        (voir REFERENCE_TECHNIQUE.md §5.1 et celle d'eoqual-phaseretrieval
        §10.3). Le contour principal d'une pupille (disque, anneau) n'en
        bénéficie pas mesurablement (< 0,3 % dès 64 px d'ouverture) et
        n'est volontairement pas concerné.

0.3.0 (2026-11-02)

:   -   `psf.airy_radius_px` : rayon du premier anneau noir en pixels
        (`1.22 λ f / (D p)`), repris d'eoqual-phaseretrieval
        (`simulation.star_profiles.airy_radius_from_wavelength`) ; utilisé
        par eoqual-deconvolution (`psf.system_psf`).

0.2.0 (2026-10-29)

:   -   `license.txt` : titulaire des droits (Olivier Amram) au lieu du
        nom du module.
    -   `kernel` : `psf2otf` et `convolve_circular` (repris
        d'eoqual-measure, `synthetic.processing`) ; utilisés par
        eoqual-measure et eoqual-deconvolution.
    -   `psf.integrated_profile` : profils gaussien (exact, par `erf`),
        Moffat et Airy intégrés sur le pixel (repris d'eoqual-phaseretrieval,
        `simulation.star_profiles.integrated_star_profile`) ; ajout de la
        rotation de la gaussienne ; même convention de centre pour les
        trois profils (centre du pixel `i` en `i`) — l'original décale
        Moffat et Airy d'un demi-pixel par rapport à la gaussienne.
    -   `noise` : `estimate_noise_sigma` (Donoho & Johnstone), en numpy
        seul, identique à `skimage.restoration.estimate_sigma` (écart
        ≤ 1e-15) ; utilisé par eoqual-denoising et eoqual-deconvolution.

0.1.0 (2026-10-11)

:   -   Première version : `fourier` (TFD d'image, avec note technique
        et notebook d'illustrations), `edge` (extrait d'eoqual-measure, `bin_profile` repris
        d'eoqual-metrics), `bayer` (quatre motifs, table unique), `psf`
        (Airy, Strehl, profil radial, énergie encerclée), `detrend`,
        `tiling` (extrait d'eoqual-metrics).
    -   `lsf_to_mtf` normalise par la composante continue (et non par le
        maximum sur les fréquences positives, variante courante qui
        surestime la MTF d'environ 1 %) ; option `n_fft` (zéro-padding).
    -   `extract_bayer_planes` ignore la dernière ligne ou colonne d'une
        mosaïque de dimension impaire.
