# eoqual-core

Socle numérique commun aux modules (numpy/scipy seulement) : TFD d'image sans artefacts de bord, chaîne ESF → LSF → MTF, motifs de Bayer, PSF (Airy, profils intégrés sur le pixel, Strehl, énergie encerclée), polynômes de Zernike et PSF d'une pupille aberrée, FTM analytiques, fonction de transfert d'un noyau, estimation du bruit — installé automatiquement avec les modules qui l'utilisent.

- [Documents techniques](technique/index.md) : principe, mise en œuvre,
  validation et limites des méthodes.
- [Notes de version](changelog.md) : ce qui change d'une version à l'autre.
- [Référence de l'API](api/index) : générée à partir du code source.

```{toctree}
:hidden:
:maxdepth: 2

technique/index
changelog
api/index
```
