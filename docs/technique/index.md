# Documents techniques

Ces documents décrivent l'état présent du code : principe des méthodes,
mise en œuvre, validation, choix de conception et limites. Ce qui change
d'une version à l'autre est dans les [notes de version](../changelog.md).

| Document | Contenu |
|---|---|
| [Référence technique](reference.md) | Organisation en sous-paquets, conventions de centre et de grille ; optique (pupille et Zernike, PSF, FTM analytiques, passages entre elles), TFD et noyaux, FTM par bord et bruit, Bayer, détrend et tuiles |
| [Transformée de Fourier d'une image](tf-image.md) | Décomposition périodique + lisse, déquantification, indice de netteté SI |

```{toctree}
:hidden:
:maxdepth: 2

reference
tf-image
```
