# Référence technique — eoqual-core

Principe, conventions et limites de chaque brique. Le code de chaque
fonction porte le détail (docstrings) ; ce document donne la vue
d'ensemble, les relations entre briques et les pièges.

## 1. Organisation et conventions communes

### 1.1 Sous-paquets

Les modules sont classés en cinq sous-paquets et s'importent par leur
chemin complet (`from eoqual.core.optics.mtf import diffraction_mtf`) :

| Sous-paquet | Module | Fonctions | Section |
|---|---|---|---|
| `optics` | `pupil` | `NOLL_NAMES`, `polar_grid`, `pupil_mask`, `annular_pupil` (obsolète), `noll_indices`, `zernike_radial`, `zernike`, `zernike_basis`, `orthonormalize` (`OrthonormalBasis`), `phase_from_coefficients`, `psf_from_phase` | §2.1 |
| | `psf` | `airy_psf`, `airy_radius_px`, `annular_airy`, `integrated_profile`, `supersampled_coverage`, `strehl_ratio`, `radial_profile`, `encircled_energy`, `mtf_from_psf` | §2.2 |
| | `mtf` | `diffraction_mtf`, `pixel_mtf`, `motion_mtf`, `gaussian_mtf`, `jitter_mtf`, `disk_mtf`, `nonoptical_otf`, `gaussian_sigma_for_mtf`, `cutoff_frequency`, `q_parameter` | §2.3 |
| | `wavefront` | `wavefront_to_phase`, `phase_to_wavefront`, `focal_shift_to_defocus`, `defocus_to_focal_shift`, `defocus_to_pv`, `pv_to_defocus`, `marechal_strehl`, `rms_from_strehl`, `wavefront_rms` | §2.5 |
| `fourier` | `transform` | `perdecomp`, `translate`, `dequantize`, `frequencies`, `spectrum`, `boundary_jump` | §3.1 |
| | `kernel` | `psf2otf`, `convolve_circular` | §3.2 |
| `estimation` | `edge` | `bin_profile`, `esf_to_lsf`, `lsf_to_mtf`, `derivative_correction`, `pixel_aperture_correction`, `mtf_at`, `frequency_at`, `fwhm`, `rer` | §4.1 |
| | `noise` | `estimate_noise_sigma`, `finest_diagonal_detail` | §4.2 |
| `sensor` | `bayer` | `BAYER_PATTERNS`, `BAYER_SAMPLING_FACTOR`, `bayer_offsets`, `bayer_masks`, `extract_bayer_planes` | §5 |
| `image` | `detrend` | `fit_plane_residual` | §6 |
| | `tiling` | `tile_bounds`, `tile_slices`, `grid_slices` | §6 |

Un module va dans le sous-paquet de ce qu'il modélise (optique, capteur)
ou de ce qu'il fait (transformée, estimation sur image, utilitaire
d'image). Un sous-paquet n'importe pas les fonctions de ses modules :
chaque fonction a un seul chemin. Une brique n'entre dans eoqual-core que
si deux modules consommateurs au moins l'utilisent, et ne dépend que de
numpy et scipy.

### 1.2 Conventions

- Images 2D `(M, N)`, indices `(ligne, colonne)`.
- Fréquences en cycles par unité d'échantillonnage : cycles/pixel pour une
  image, 0.5 = Nyquist.
- MTF normalisées à 1 en fréquence nulle.
- Aucune fonction ne modifie ses entrées.

### 1.3 Centres et grilles

Les briques n'utilisent pas toutes le même centre ; c'est la première
chose à vérifier quand deux résultats diffèrent d'un demi-pixel.

| Brique | Centre | Remarque |
|---|---|---|
| `optics.pupil.polar_grid`, `psf_from_phase`, `optics.psf.mtf_from_psf` | pixel `N // 2` | convention de `np.fft.fftshift` : pupille et PSF centrées sur le même pixel |
| `optics.pupil.zernike_basis(nterms, npix)` sans grille | `(N − 1) / 2` | disque inscrit de poppy, reproduit à 1e-15 près ; passer `rho, theta` de `polar_grid` pour le centre `N // 2` |
| `optics.psf.integrated_profile` | donné par l'appelant | le pixel `i` couvre `[i − 0.5, i + 0.5]` : centre entier = milieu d'un pixel |
| `optics.psf.airy_psf`, `radial_profile`, `encircled_energy` | `(N − 1) / 2` | centre géométrique du cadre : entre deux pixels pour `N` pair. Une PSF issue de `psf_from_phase` (centre `N // 2`) se compare à `airy_psf` sur un cadre de taille impaire, où les deux centres coïncident |
| `fourier.kernel.psf2otf` | pixel `(kh // 2, kw // 2)` du noyau, ramené à l'origine | noyau symétrique → fonction de transfert réelle |

## 2. `optics` — pupille, PSF et FTM

Trois descriptions d'une même optique : la **pupille** (amplitude et
phase, §2.1), la **PSF** (réponse impulsionnelle dans le plan focal,
§2.2) et la **FTM** (module de sa transformée de Fourier, §2.3). La
§2.4 donne les passages de l'une à l'autre, la §2.5 les conversions du
front d'onde (phase, défocalisation, Strehl).

### 2.1 `optics.pupil` — front d'onde et PSF de diffraction

Utilisé par eoqual-phaseretrieval (modèle direct de la récupération de
phase) et eoqual-deconvolution (PSF paramétrique de `blind_optics`).

- **Grille** (`polar_grid`) : cadre `N × N` centré en `N // 2`, la
  convention de `np.fft.fftshift`, si bien que le centre de la pupille
  et celui de la PSF tombent sur le même pixel ; `rho = 1` au bord d'une
  ouverture de diamètre `aperture_px` (rayon `aperture_px // 2`), non
  borné à 1 (un masque se définit par `rho <= 1`).
- **Pupille de télescope** (`pupil_mask`), **générateur unique de
  pupille d'EOQual** (eoqual-deconvolution, eoqual-phaseretrieval et
  eoqual-measure en tirent tous leurs masques) : disque de rayon réel
  `radius` [px], obturation centrale et bras d'araignée, centre `N // 2`
  par défaut. Chaque pixel vaut la fraction de sa surface dans la pupille
  (`supersampled_coverage`, `supersample` sous-pixels par côté, 4 par
  défaut) : un bras fin ou un bord ne dépend pas de l'alignement
  sous-pixel de la grille. Les bras sont des **demi-droites** issues du
  centre, `spiders` bras régulièrement répartis à partir de
  `spider_angle` (convention de `theta`), de largeur totale
  `spider_width` en fraction du **diamètre** ; un nombre impair de bras
  rend la pupille non centrosymétrique (ce qui modifie les ambiguïtés de
  signe de la récupération de phase). Tests : nombre de bras compté sur
  un cercle (3, 4 et 6) ; surface égale à celle de l'anneau moins `n`
  rectangles `spider_width · D × R(1 − ε)` à 0,2 % près ; avec
  `supersample = 1`, identique à `annular_pupil` ; centrosymétrie exacte
  à 4 bras, rompue à 3. Avec `spider_supersample` différent de
  `supersample`, les bras sont évalués à part et la transmission vaut
  contour × (1 − couverture des bras) : c'est ainsi qu'eoqual-phaseretrieval
  garde un contour binaire (`supersample=1`) et des bras anti-crénelés.
- `annular_pupil` (masque binaire `ε ≤ rho ≤ 1` sur `polar_grid`) est
  obsolète (`DeprecationWarning`) : `pupil_mask((N, N), aperture_px // 2,
  obscuration=ε, supersample=1)` donne le même masque.
- **Zernike** (Noll 1976) : `Z_j = N_n^m R_n^|m|(ρ) · {cos, sin}(|m|θ)`,
  `R_n^m(ρ) = Σ_k (−1)^k (n−k)! / (k! ((n+m)/2−k)! ((n−m)/2−k)!) ρ^(n−2k)`,
  normalisation `N = √(n+1)` (`m = 0`) ou `√(2(n+1))` : chaque mode a une
  valeur RMS de 1 sur le disque unité, si bien qu'un coefficient est
  directement l'écart RMS de front d'onde qu'il apporte et que les écarts
  s'ajoutent en quadrature (`σ_W² = Σ a_j²`, piston exclu). Indice
  `j` pair : cosinus, impair : sinus ; `noll_indices` reproduit le
  tableau 1 de Noll. `zernike_basis(nterms, npix)` sans grille explicite
  utilise le disque inscrit centré en `(N − 1)/2` de poppy, qu'elle
  reproduit à 1e-15 près (test) — la base d'eoqual-phaseretrieval reste
  ainsi inchangée après le passage de poppy à ce module.
- **Noms usuels** (`NOLL_NAMES`) : `piston`, `tilt_x`, `tilt_y`,
  `defocus`, `astig_45`, `astig_0`, `coma_y`, `coma_x`, `trefoil_y`,
  `trefoil_x`, `spherical` pour `j` = 1 à 11. `x` est l'axe des
  colonnes, `y` celui des lignes ; un nom en `_x` (ou `astig_0`) porte le
  cosinus, un nom en `_y` (ou `astig_45`) le sinus. Au-delà de `j = 11`,
  on désigne le mode par son indice.
- **Base orthonormée sur une pupille réelle** (`orthonormalize`) : sur
  une pupille obstruée ou portant des araignées, les modes de Noll ne
  sont plus orthogonaux. Gram-Schmidt modifié (Golub et Van Loan,
  §5.2.8), avec une seconde passe pour la stabilité, construit des modes
  orthonormés pour le produit scalaire `<a|b> = Σ a b w / Σ w` pondéré
  par le masque `w` (binaire ou anti-crénelé). Le mode `i` est la partie
  de `basis[i]` orthogonale aux précédents : l'ordre et le signe sont
  conservés, et le premier mode reste le piston. Le résultat
  (`OrthonormalBasis`) donne les `modes`, la matrice de passage `r`,
  triangulaire supérieure, telle que `basis[j] · mask = Σ_i r[i, j]
  modes[i]`, et les indices `kept` des modes retenus :
  - des coefficients de Noll `a` deviennent `c = r @ a` dans la base
    orthonormée, et `a = solve_triangular(r, c)` au retour ;
  - l'écart RMS vrai, piston exclu, est `‖c[1:]‖`, sur toute pupille ;
  - un mode linéairement dépendant des précédents sur le masque (norme
    résiduelle < `rtol` fois la norme initiale) lève une erreur, ou est
    écarté avec `drop_dependent=True`.

  Sur un anneau, les modes obtenus sont les polynômes annulaires de
  Mahajan (1981) ; le test compare la défocalisation à
  `√3 (2ρ² − 1 − ε²) / (1 − ε²)` à 0,01 près (ε = 0,3 et 0,5, pupille de
  256 px). Au-delà des premiers ordres, la ré-orthogonalisation mélange
  les modes et le nom usuel ne s'applique plus.
- **PSF** (`psf_from_phase`) : `h = |TF(P · e^{iφ})|²`, somme 1, centrée
  en `N // 2`. Une ouverture de `D_px` pixels dans un cadre de `N`
  pixels donne un pixel focal de `(D_px/N) · λ/D` : `N = 2 D_px` est
  l'échantillonnage de Nyquist. Validation : sans aberration, la tache
  d'Airy analytique (`airy_psf`) à 1 % du pic près ; avec une
  défocalisation de 0,05 onde RMS, le rapport de Strehl suit
  l'approximation de Maréchal `exp(−(2πσ_W)²)` à 0,01 près.

### 2.2 `optics.psf` — PSF de synthèse et qualité d'une PSF

- `airy_psf` : PSF de diffraction d'une pupille circulaire non obturée,
  somme 1, échelle donnée en rad/pixel.
- `airy_radius_px` : rayon du premier anneau noir en pixels (`1.22 λ f /
  (D p)`).
- `annular_airy(r, first_zero_radius, obscuration)` : profil de
  diffraction d'une pupille annulaire, normalisé à 1 au centre,
  `I(v) = [2J₁(v)/v − ε² · 2J₁(εv)/(εv)]² / (1 − ε²)²` avec
  `v = 3,8317 r / r₀` et `r₀` le premier zéro de la pupille pleine
  (Born et Wolf ; Mahajan 2001). Valeur ponctuelle, non intégrée sur le
  pixel. Vérifié contre `psf_from_phase` d'une pupille de 128 px dans un
  cadre de 512 (ε = 0 et 0,4) : écart < 5·10⁻³ du pic sur 25 px.
- `mtf_from_psf` : FTM d'une PSF échantillonnée, `|TF(h)| / Σh`, centre
  `N // 2` ; axe des fréquences `np.fft.fftshift(np.fft.fftfreq(n))`
  cycles/pixel. Sur la même PSF, elle suit `diffraction_mtf` de coupure
  `D_px / N` à 3·10⁻³ près.
- `integrated_profile` : profil (gaussien, Moffat, Airy) intégré sur la
  surface de chaque pixel plutôt qu'échantillonné à son centre —
  gaussien par la fonction d'erreur (exact), Moffat/Airy par
  sur-échantillonnage. Même convention de centre pour les trois profils
  (centre du pixel `i` en `i`).
- `strehl_ratio` : rapport des pics. N'a de sens que si les deux PSF ont
  même normalisation, même échantillonnage et même bande spectrale ; un
  rapport > 1.02 émet un avertissement (incohérence, pas optique
  « meilleure que la diffraction »).
- `radial_profile` : moyenne par rayon entier.
- `encircled_energy` : fraction de l'énergie dans un disque de rayon `r`
  (somme des pixels dont le centre est dans le disque). Vérifié sur Airy :
  0.838 au premier anneau noir (1.22 λ/D). Le fond doit être retiré
  avant : un fond résiduel fausse la normalisation.


#### `supersampled_coverage` — couverture sous-pixel d'une forme géométrique


Évalue une fonction de forme `shape_func(y, x)` (vrai/faux ou une valeur)
sur une grille `supersample` fois plus fine par pixel de sortie, puis
moyenne chaque bloc `supersample x supersample` — un filtre boîte, donc
la fraction de surface réellement couverte par la forme dans chaque
pixel, plutôt que la valeur prise en son seul centre.

Généralisation de deux implémentations privées, quasi identiques,
trouvées chacune dans un module consommateur (règle des « deux modules
au moins » du README) :

- `eoqual.deconvolution.psf._supersampled` (disque de défocalisation,
  filé linéaire — formes géométriques simples en espace image) ;
- le besoin équivalent dans `eoqual.phaseretrieval.pupil.PupilGenerator`
  pour adoucir le bord des bras d'araignée d'une pupille générée
  analytiquement (contour principal et obstruction centrale non
  concernés — voir ci-dessous).

**Pourquoi le contour principal d'une pupille n'a pas besoin de ça, mais
ses bras d'araignée si** (étude menée côté eoqual-phaseretrieval,
§10.3 de sa documentation technique) :

- un bord binaire (disque, anneau) converge vers la forme continue en
  ~1/aperture_px : déjà < 0,3 % d'erreur de PSF dès 64 px d'ouverture, le
  régime normal de ce code — pas de gain mesurable à en tirer ici ;
- un bras d'araignée fin (largeur de l'ordre du pixel) n'a pas cette
  marge : un seuillage binaire donne une largeur/transmission qui dépend
  de façon quasi aléatoire de l'alignement sous-pixel de la grille — un
  artefact purement numérique (la pupille physique ne « sait » pas où
  elle tombe sur la grille), mesuré jusqu'à 2 % d'écart de PSF et 1,5 %
  de Strehl rien qu'en déplaçant le masque d'une fraction de pixel, réduit
  à 0,2 %/0,2 % avec `supersampled_coverage` (facteur ~10).

### 2.3 `optics.mtf` — FTM analytiques

Formules fermées des contributeurs élémentaires d'un système imageur,
pour les modèles de budget, les vérités terrain synthétiques et les FTM
cibles. Fréquences en cycles/pixel, longueurs en pixels, valeur 1 en
fréquence nulle. La FTM d'une chaîne est le produit des FTM de ses
contributeurs. Une FTM *mesurée* (bord incliné) relève de `edge`.

| Fonction | Formule | Variable |
|---|---|---|
| `diffraction_mtf(f, cutoff, obstruction=0)` | $\frac{2}{\pi}\left[\arccos\nu - \nu\sqrt{1-\nu^2}\right]$, $\nu = f/f_c$ | radiale |
| `pixel_mtf(f, fill_factor=1)` | $\operatorname{sinc}(c\,f)$ | par axe |
| `motion_mtf(f, length)` | $\operatorname{sinc}(d\,f)$ | direction du mouvement |
| `gaussian_mtf(f, sigma)`, `jitter_mtf` | $\exp(-2\pi^2\sigma^2 f^2)$ | radiale |
| `disk_mtf(f, radius)` | $2 J_1(2\pi R f) / (2\pi R f)$ | radiale |

avec $\operatorname{sinc}(x) = \sin(\pi x)/(\pi x)$.

**FTO hors optique sur une grille FFT.** `nonoptical_otf(n, oversample,
jitter_sigma=, smear_length=, smear_angle=, diffusion_sigma=)` rend, sur
la grille de fréquences d'une FFT `n × n` dont l'échantillon vaut
`1/oversample` pixel, le produit de la gigue, de la diffusion (gaussiennes,
fréquence radiale) et du filé (sinc signé le long de la direction
`smear_angle`). Multipliée par la FFT d'une PSF optique échantillonnée
finement, elle applique le flou hors optique avant l'intégration sur le
pixel : c'est le noyau commun du calcul de PSF d'instrument
(eoqual-deconvolution) et du modèle d'instrument de la récupération de
phase (eoqual-phaseretrieval).

- **Coupure et Q.** `cutoff_frequency` donne $f_c = p/(\lambda N)$ en
  cycles/pixel, `q_parameter` $Q = \lambda N / p$ (Fiete, 1999) : $f_c =
  1/Q$. À $Q = 2$, la coupure optique tombe au Nyquist.
- **Obstruction centrale.** La pupille annulaire est un disque de rayon 1
  moins un disque de rayon $\varepsilon$. Son autocorrélation, à un
  décalage $2\nu$, vaut $[A(1,1) + A(\varepsilon,\varepsilon) -
  2A(1,\varepsilon)] / [\pi(1-\varepsilon^2)]$, où $A(r_1, r_2)$ est
  l'aire commune de deux disques (O'Neill, 1956). L'obstruction abaisse
  les moyennes fréquences et relève légèrement les hautes. Les bras
  d'araignée ne sont pas modélisés : pour une pupille quelconque, passer
  par `pupil.psf_from_phase` puis `kernel.psf2otf`.
- **Séparabilité.** Le pixel carré et le filé agissent le long d'un axe :
  FTM 2D du pixel $= $ `pixel_mtf(fx) * pixel_mtf(fy)` ; le filé ne touche
  que la direction du mouvement (FTM 1 perpendiculairement).
- **Filé et gigue.** Le filé est un mouvement régulier pendant
  l'intégration (PSF en segment, FTM en sinc) ; la gigue est un
  déplacement aléatoire rapide, supposé gaussien (FTM gaussienne).
- **Signe.** Pixel, filé et disque ont des lobes négatifs (inversion de
  contraste). Par défaut, ces fonctions renvoient le module (FTM) ;
  `signed=True` donne l'OTF réelle, utile pour reconstruire une ESF ou
  composer des contributeurs dont un seul est négatif.
- **Disque.** Défocalisation *géométrique* (flou grand devant la tache de
  diffraction), premier zéro à $0{,}610/R$. Une défocalisation faible se
  modélise par une phase de pupille (`pupil`).
- **Paramètres en tableau.** `length`, `sigma` et `radius` peuvent être
  des tableaux, diffusés contre `f` (broadcasting numpy) : une FTM pour de
  nombreux tirages d'un coup (Monte-Carlo). Le filé accepte une longueur
  signée (sens du mouvement), sans effet sur la FTM.
- **Inverse gaussienne.** `gaussian_sigma_for_mtf(value, f)` donne
  $\sigma = \sqrt{-\ln(\text{value}) / (2\pi^2 f^2)}$, par exemple la
  gaussienne qui vaut 0,3 au Nyquist.

Validation (tests) : diffraction comparée à l'autocorrélation par FFT
d'une pupille échantillonnée de 256 px de diamètre ($\varepsilon$ = 0 ;
0,3 ; 0,5), écart < 5·10⁻³ ; filé et disque comparés à la TFD de leur
PSF échantillonnée finement ; pixel à $2/\pi$ au Nyquist.

### 2.4 Passages entre pupille, PSF et FTM

| De | Vers | Brique | Relation |
|---|---|---|---|
| coefficients de Zernike $a_j$ [rad] | phase | `pupil.phase_from_coefficients` | $\varphi = \sum_j a_j Z_j$ ; écart RMS $\sigma_\varphi = \sqrt{\sum a_j^2}$ sur pupille pleine (base orthonormée) |
| phase, pupille | PSF | `pupil.psf_from_phase` | $h = \lvert \mathrm{TF}(P\,e^{i\varphi}) \rvert^2$, somme 1 |
| PSF | OTF | `kernel.psf2otf` | $H = \mathrm{TF}(h)$ sur la grille FFT (noyau ramené à l'origine) ; FTM $= \lvert H \rvert$ |
| PSF centrée | FTM centrée | `psf.mtf_from_psf` | $\lvert \mathrm{TF}(h) \rvert / \sum h$, fréquence nulle en `N // 2` |
| pupille sans aberration | PSF | `psf.annular_airy` | profil analytique, pupille pleine ou annulaire |
| coefficients de Noll, masque | base orthonormée | `pupil.orthonormalize` | $c = r\,a$, écart RMS $\lVert c_{1:} \rVert$ sur toute pupille |
| pupille sans aberration | FTM | `mtf.diffraction_mtf` | autocorrélation de la pupille, forme fermée |
| PSF | Strehl | `psf.strehl_ratio` | rapport des pics, Maréchal $S \approx e^{-\sigma_\varphi^2}$ (`wavefront.marechal_strehl`) |
| optique (λ, N, p) | coupure, Q | `mtf.cutoff_frequency`, `mtf.q_parameter` | $f_c = p / (\lambda N) = 1/Q$ |

**Échantillonnage du calcul par FFT.** Une ouverture de $D_\text{px}$
pixels dans un cadre de $N$ pixels donne une PSF dont le pixel vaut
$(D_\text{px}/N)\,\lambda/D$, et une FTM de coupure $D_\text{px}/N$
cycles par pixel de cette PSF. Pour une optique de facteur $Q$ échantillonnée
au pas du détecteur, choisir $N/D_\text{px} = Q$. Le test
`test_chain_pupil_psf_otf_matches_diffraction_mtf` vérifie la chaîne
`pupil_mask` → `psf_from_phase` → `psf2otf` contre
`diffraction_mtf` (ε = 0 ; 0,2 ; 0,35) à 2·10⁻³ près.

**Pupille obstruée.** Les modes de Zernike ne sont orthonormés que sur le
disque plein. Sur une pupille annulaire, $\sqrt{\sum a_j^2}$ n'est plus
l'écart RMS du front d'onde : le calculer sur la carte
(`wavefront.wavefront_rms`) ou par la base orthonormée
(`pupil.orthonormalize`). Exemple : une défocalisation pure $a_4$ sur un
anneau d'obturation $\varepsilon$ a un écart RMS $a_4(1-\varepsilon^2)$,
soit 0,75 $a_4$ pour $\varepsilon$ = 0,5.

**FTM analytique ou calculée.** `diffraction_mtf` suffit pour une
pupille circulaire ou annulaire sans aberration ; une pupille quelconque
(bras d'araignée, segments) ou aberrée passe par `psf_from_phase` puis
`psf2otf`. La FTM du système est le produit de la FTM optique, de
`pixel_mtf` et des contributeurs de mouvement (`motion_mtf`,
`jitter_mtf`). Une FTM mesurée sur image relève de `estimation.edge`
(§4.1).

### 2.5 `optics.wavefront` — conversions de front d'onde

Formules de passage indépendantes de l'unité de longueur : toutes les
longueurs d'un appel dans la même unité (mètres, nanomètres, ou ondes avec
`wavelength = 1`). Les fonctions acceptent des tableaux.

| Fonction | Formule |
|---|---|
| `wavefront_to_phase(W, λ)`, `phase_to_wavefront` | $\varphi = 2\pi W / \lambda$ |
| `focal_shift_to_defocus(Δz, N)`, `defocus_to_focal_shift` | $a_4 = \Delta z / (16\sqrt{3}\,N^2)$ |
| `defocus_to_pv(a₄)`, `pv_to_defocus` | $\text{PV} = W_{020} = 2\sqrt{3}\,a_4$ |
| `marechal_strehl(σ, λ=1)`, `rms_from_strehl` | $S \approx \exp(-(2\pi\sigma/\lambda)^2)$ |
| `wavefront_rms(W, mask)` | écart-type de $W$ pondéré par le masque |

- **Défocalisation.** Un déplacement axial $\Delta z$ du plan image, à
  l'ouverture de travail $N = f/D$, produit le terme $W_{020}\,\rho^2$
  avec $W_{020} = \Delta z / (8N^2)$ (approximation paraxiale, Goodman).
  Ce terme vaut $a_4 Z_4$ à un piston près, $Z_4 = \sqrt{3}(2\rho^2 - 1)$,
  d'où $W_{020} = 2\sqrt{3}\,a_4$, qui est aussi le PV sur la pupille
  pleine. Ordre de grandeur : à F/10 et 550 nm, une onde PV correspond à
  $\Delta z$ = 0,44 mm et $a_4$ ≈ 159 nm RMS. Sur un anneau
  d'obturation $\varepsilon$, le PV effectif est
  $W_{020}(1-\varepsilon^2)$.
- **Maréchal.** La forme exponentielle de l'approximation de Maréchal
  (Mahajan, 1983) vaut pour les petites aberrations, $\sigma \lesssim
  \lambda/10$ ($S \gtrsim 0{,}7$). $\sigma$ est l'écart RMS piston
  exclu, calculé sur la pupille réelle. `rms_from_strehl` refuse un
  Strehl hors de $]0, 1]$.
- **Écart RMS.** `wavefront_rms` est juste sur toute pupille (obturation,
  araignées, masque anti-crénelé) ; il retire le piston pondéré.

Validation (tests) : $\Delta z$ = 0,44 mm à F/10 donne une onde PV à
550 nm ; le PV d'une carte $a_4 Z_4$ échantillonnée vaut $2\sqrt{3}\,a_4$
à 10⁻³ près ; l'écart RMS d'une défocalisation sur un anneau
$\varepsilon$ = 0,5 vaut $0{,}75\,a_4$ à 5·10⁻³ près ; Maréchal et son
inverse s'annulent.

## 3. `fourier` — transformée de Fourier et noyaux

### 3.1 `fourier.transform` — TFD d'image sans artefacts de bord

**Problème.** La TFD suppose l'image périodique. Les bords opposés d'une
image réelle ne se raccordent pas : le pavage du plan présente des
coutures, dont la TF forme une « croix » sur les axes du spectre,
étrangère au contenu de l'image. Elle fausse toute analyse fréquentielle
(netteté, MTF, bruit, détection de raies).

**`perdecomp` (Moisan, 2011).** Décompose `u = p + s` : `s` est lisse,
de moyenne nulle, solution d'une équation de Poisson périodique dont le
second membre ne vit que sur le bord ; `p` est périodique et garde tout
le contenu de l'image. Le laplacien périodique étant diagonal en Fourier,
le calcul coûte `O(MN log MN)`. Caractérisation testée :
`Δ_per p = Δ_intérieur u`.

**`translate`.** Translation sous-pixel par déphasage
`exp(-2iπ(ξ_y dy + ξ_x dx))` (interpolation de Shannon, périodique).
À appliquer sur une image (quasi) périodique, sinon les sauts de bord
produisent des oscillations de Gibbs : `perdecomp` d'abord. Pour une
taille paire, la ligne de Nyquist n'a pas de partenaire symétrique : la
partie réelle est gardée.

**`dequantize`.** Translation de (1/2, 1/2) pixel : les valeurs ne sont
plus entières, ce qui supprime la structure artificielle de la
quantification (utile aux indices fondés sur la phase). Ce n'est pas la
multiplication par `(-1)^(x+y)`, qui décale le spectre sans déplacer
l'image.

**`spectrum`.** Spectre centré avec prétraitement `raw`, `perdecomp`
(recommandé) ou `hann` (atténue les bords mais élargit les raies).

**`boundary_jump`.** Saut moyen entre bords opposés : diagnostic de
périodicité, de l'ordre des différences entre voisins pour une image bien
raccordée.

### 3.2 `fourier.kernel` — fonction de transfert d'un noyau

- **`psf2otf(kernel, shape)`** : complète le noyau par des zéros jusqu'à
  `shape`, ramène son centre `(kh // 2, kw // 2)` à l'origine par décalage
  circulaire, puis prend la FFT. Fréquences dans l'ordre de
  `np.fft.fftfreq` (zéro en `[0, 0]`). La fonction de transfert d'un noyau
  symétrique est réelle. Erreur si le noyau dépasse `shape`.
- **`convolve_circular(image, kernel)`** : `IFFT(FFT(image) · psf2otf)`,
  partie réelle ; accepte une pile `(..., H, W)`. La relation spectrale $Y = H X$ est alors exacte, ce que
  veulent les données synthétiques de déconvolution et de débruitage.

La convolution circulaire suppose l'image périodique : sur une image
réelle, traiter les bords d'abord (prolongement miroir ou `perdecomp`,
§3.1). Pour construire un noyau : `optics.psf.integrated_profile`,
`optics.psf.airy_psf` ou `optics.pupil.psf_from_phase`.

## 4. `estimation` — mesures sur image

### 4.1 `estimation.edge` — du profil de bord à la MTF

Le module part d'un profil **déjà projeté** sur la normale au bord ; la
détection du bord reste chez l'appelant.

1. **`bin_profile`** : moyenne par bins de `1/oversample` pixel des
   échantillons projetés ; bins vides comblés par interpolation linéaire ;
   `None` si plus de la moitié des bins sont vides.
2. **`esf_to_lsf`** : dérivation (`gradient` ou Savitzky-Golay), puis
   fenêtrage/lissage (`tukey` par défaut, `savgol`, `gaussian`, `none`).
3. **`lsf_to_mtf`** : module de la FFT de la LSF, **normalisé par la
   composante continue** (intégrale de la LSF = saut de l'ESF) ;
   `n_fft` permet un zéro-padding (grille de fréquences plus fine, sans
   information nouvelle).
   Normaliser par le maximum sur les seules fréquences positives — variante
   courante — normalise en fait par la valeur au premier bin
   `1/(N dx)` : la MTF est surestimée partout d'environ
   `1/MTF(1/(N dx))`, soit ~1 % pour une PSF gaussienne de 1 px sur un
   profil de 40 px.
4. **Corrections** : `derivative_correction` divise par `sinc(f dx)`
   (atténuation des différences finies) ; `pixel_aperture_correction`
   divise par `sinc(f p)` pour retirer la MTF du pixel. Toutes deux
   amplifient le bruit près de leurs zéros.
5. **Grandeurs dérivées** : `mtf_at` (MTF@Nyquist avec 0.5),
   `frequency_at` (MTF50 avec 0.5 ; NaN si jamais atteint), `fwhm`, `rer`.

**FWHM.** Prendre le premier et le dernier point au-dessus du
demi-maximum sur tout le domaine casse dès qu'un rebond de bruit isolé,
loin du pic, repasse au-dessus du seuil (observé : 22 px au lieu de
2-3 px). `fwhm` prend la première traversée de part et d'autre du pic.

**RER** (Relative Edge Response, GIQE 5) : `ESF(c + 0.5) - ESF(c - 0.5)`
sur une ESF normalisée dans [0, 1], sans FFT ni fenêtrage.

### 4.2 `estimation.noise` — écart-type d'un bruit blanc

Estimateur de Donoho et Johnstone (1994) : la sous-bande d'ondelettes
diagonale la plus fine (`finest_diagonal_detail`, ondelette de Daubechies
`db2`, prolongement symétrique) contient surtout du bruit ;
`estimate_noise_sigma` renvoie la médiane des valeurs absolues de ses
coefficients divisée par $\Phi^{-1}(3/4) \approx 0{,}6745$.

- Mêmes conventions que `pywt.dwtn(..., "db2")` : même résultat que
  `skimage.restoration.estimate_sigma` à 1e-15 près (test), sans
  dépendre de PyWavelets.
- Hypothèses : bruit additif, blanc, de variance uniforme. Pour un bruit
  dépendant du signal ($\mathrm{Var} = a + bL$), l'estimation donne une
  valeur moyenne sur l'image ; la modélisation par niveau relève
  d'eoqual-measure.
- Les textures très fines (de période proche de 2 pixels) passent dans la
  sous-bande diagonale et font surestimer le bruit.

## 5. `sensor.bayer` — motifs de Bayer

Une seule table, `BAYER_PATTERNS`, donne la position de chaque composante
dans le bloc 2x2 pour `RGGB`, `BGGR`, `GRBG`, `GBRG` (nom lu ligne par
ligne depuis le pixel en haut à gauche : `GBRG` = `G B` / `R G`).
`extract_bayer_planes`, `bayer_masks` et `bayer_offsets` en dérivent
toutes, ce qui interdit les incohérences entre fonctions (un test vérifie
que chaque motif correspond à son nom).

Pour une mosaïque de dimension impaire, la dernière ligne ou colonne
(bloc 2x2 incomplet) est ignorée : tous les plans ont la forme
`(H // 2, W // 2)`.

Un plan extrait est à moitié résolution : ses fréquences, exprimées par
pixel du plan, se convertissent par pixel physique en les multipliant par
`BAYER_SAMPLING_FACTOR = 0.5`. Le plan `G` (moyenne de G1 et G2) mélange
deux positions physiques : son décalage `bayer_offsets()["G"]` est une
approximation à une fraction de pixel près.

## 6. `image` — retrait de tendance et tuiles

- `fit_plane_residual` : résidu après ajustement d'un plan par moindres
  carrés, pour ne pas compter un gradient d'éclairement comme du bruit.
- `tile_bounds` / `tile_slices` : tuiles de taille fixe chevauchantes,
  dernière tuile alignée sur le bord ; `grid_slices` : grille `n x n`
  sans recouvrement (reste de la division ignoré).

## 7. Bibliographie

- J. W. Goodman, *Introduction to Fourier Optics*, 4e éd., W. H.
  Freeman, 2017 (OTF d'une pupille circulaire limitée par la diffraction).
- E. L. O'Neill, « Transfer function for an annular aperture », *JOSA*
  46(4), 1956, p. 285-288, doi:10.1364/JOSA.46.000285.
- R. D. Fiete, « Image quality and λFN/p for remote sensing systems »,
  *Optical Engineering* 38(7), 1999, p. 1229-1240, doi:10.1117/1.602169.
- D. L. Donoho, I. M. Johnstone, « Ideal spatial adaptation by wavelet
  shrinkage », *Biometrika* 81(3), 1994, p. 425-455.
- R. J. Noll, « Zernike polynomials and atmospheric turbulence », *JOSA*
  66(3), 1976, p. 207-211.
- L. Moisan, « Periodic plus smooth image decomposition », *J. Math.
  Imaging Vision* 39(2), 2011, p. 161-179.
- G. Blanchet, L. Moisan, « An explicit sharpness index related to global
  phase coherence », *ICASSP* 2012, p. 1065-1068 (déquantification).
- ISO 12233:2017, *Photography — Electronic still picture imaging —
  Resolution and spatial frequency responses*.
- P. D. Burns, « Slanted-Edge MTF for Digital Camera and Scanner
  Analysis », *Proc. IS&T PICS*, 2000, p. 135-138.
- L. Harrington et al., « General Image Quality Equation: GIQE Version
  5 », NGA, 2015.
- M. Born, E. Wolf, *Principles of Optics*, Cambridge University Press
  (tache d'Airy, énergie encerclée).
- V. N. Mahajan, « Strehl ratio for primary aberrations: some analytical
  results for circular and annular pupils », *JOSA* 72(9), 1982,
  p. 1258-1266.
- V. N. Mahajan, « Strehl ratio for primary aberrations in terms of their
  aberration variance », *JOSA* 73(6), 1983, p. 860,
  doi:10.1364/JOSA.73.000860.
- V. N. Mahajan, « Zernike annular polynomials for imaging systems with
  annular pupils », *JOSA* 71(1), 1981, p. 75-85,
  doi:10.1364/JOSA.71.000075.
- V. N. Mahajan, *Optical Imaging and Aberrations, Part II: Wave
  Diffraction Optics*, SPIE Press, 2001 (pupilles annulaires).
- G. H. Golub, C. F. Van Loan, *Matrix Computations*, 3e éd., Johns
  Hopkins University Press, 1996, §5.2.8 (Gram-Schmidt modifié).
