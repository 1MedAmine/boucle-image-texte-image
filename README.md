# Boucle image → texte → image (CUB-200-2011)

[![Tests](https://github.com/1MedAmine/boucle-image-texte-image/actions/workflows/tests.yml/badge.svg)](https://github.com/1MedAmine/boucle-image-texte-image/actions/workflows/tests.yml)
![Python 3.12 | 3.13](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue)
![Licence MIT](https://img.shields.io/badge/licence-MIT-green)

> **Projet 2 · Intelligence artificielle avancée · Master 2 IMSD**<br>
> Université de Lorraine, Nancy · Année 2026-2027

Une photo d'oiseau est décrite par un modèle, puis un second modèle **redessine l'oiseau à partir de cette seule description**. On compare ensuite l'image de départ et l'image d'arrivée pour mesurer ce que le texte a conservé.

Le projet réunit un captioner **CNN + Transformer**, un **CLIP** entraîné sur CUB, du **renforcement (SCST)** et une **diffusion latente** de 142,6 M de paramètres. Seuls les CNN partent de poids ImageNet, tout le reste est entraîné from scratch sur deux GPU T4 (Kaggle).

> **In English:** one model describes a bird photo in a single sentence, then a second model redraws the bird from that sentence alone. The project combines a CNN + Transformer captioner, a CLIP trained on CUB, reinforcement learning (SCST) and a 142.6M-parameter latent diffusion model, trained on two Kaggle T4 GPUs. On 50 species never seen in training, the generated images reach an FID of 15.93 and match their caption about as well as real photos do, according to a separately trained judge model. After the loop, colours survive but species mostly do not: 22.6% recovered, against 2% by chance and 80.2% for a real photo. The repository includes these reference points, confidence intervals, a check for copied training images, and an end-to-end test that runs on CPU.

![Une photo d'oiseau bleu, la phrase générée, puis l'image redessinée à partir de cette phrase](figures/exemple_boucle.png)

*Un cas qui marche bien. Des exemples typiques, échecs compris, sont [plus bas](#boucle-complète).*

| Résultat, sur 50 espèces jamais vues | Score | Repère |
|---|---|---|
| Réalisme des images générées (FID, plus bas = mieux) | **15,93** | DF-GAN : 14,8 ; AttnGAN : 24,0 |
| Fidélité au texte (score CLIP du juge) | **46,0** | vraies photos : 46,0 |
| Couleurs retrouvées après la boucle | **87,5 %** | même espèce : 87,6 % ; autre espèce : 77,4 % |
| Espèce retrouvée après la boucle | **22,6 %** | hasard : 2 % ; vraie photo : 80,2 % |
| CIDEr-D du captioner (décodage glouton) | **0,744** | avant renforcement : 0,520 |

📊 **[Tableaux de résultats](resultats/)** · 📓 **[Notebooks Kaggle](notebooks/)** · 🧪 **[Tester sans GPU](#tester-sans-gpu)**

---

## Le problème

Passer d'une image à un texte, puis revenir à une image, oblige à maîtriser les deux sens de conversion. La boucle permet aussi de poser une question mesurable : **quelle information survit au passage par une phrase ?**

### Les données

**[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)**, avec les descriptions de Reed et al. (2016) :

- **Images** : 11 788 photos de 200 espèces d'oiseaux, recadrées autour de l'oiseau en 256 × 256
- **Descriptions** : 10 phrases écrites par des humains pour chaque photo
- **Attributs** : 312 (couleur des ailes, forme du bec, etc.)
- **Découpage standard** : 150 espèces pour l'entraînement, **50 espèces jamais vues** pour le test (2 933 images)

---

## Architecture

![Architecture de la boucle](figures/architecture.png)

### 1. CLIP-CUB, le pont entre images et textes

Un EfficientNet-B0 et un Transformer placent images et phrases dans le même espace. L'apprentissage contrastif rapproche chaque image de sa description et l'éloigne des autres. CLIP-CUB guide la diffusion, participe à la récompense du SCST et trie les phrases et les images candidates.

Un **second CLIP, le juge** (ResNet-50 + GRU), est entraîné à part et ne sert qu'à noter. Le système n'est donc pas évalué par un modèle qui a servi à le construire. Ce juge reste imparfait sur des espèces jamais vues : pour une phrase donnée, la bonne photo est parmi ses 10 premières sur 2 933 dans 14 % des cas (hasard : 0,3 %). Ses notes se lisent donc par comparaison avec les [repères](#boucle-complète) mesurés sur de vraies photos.

### 2. Le captioner (image → texte)

- **Encodeur** : EfficientNet-B3, qui donne 64 vecteurs, un par zone de l'image, puis 3 couches de Transformer
- **Décodeur** : 6 couches de type GPT, avec attention masquée sur les mots déjà écrits et cross-attention sur les zones de l'image
- **Baseline** : CNN + LSTM avec attention (Show, Attend and Tell)

**Renforcement (SCST).** Entraîné mot par mot, le modèle est pourtant jugé sur la phrase entière. Avec le SCST, il génère 5 phrases, chacune reçoit une récompense, et celles qui dépassent la moyenne deviennent plus probables :

$$\nabla_\theta L = -\left(r(w^s) - b\right) \nabla_\theta \log p_\theta(w^s)$$

Deux récompenses sont comparées : CIDEr-D seul, puis CIDEr-D + 5 × similarité CLIP-CUB.

### 3. La diffusion latente (texte → image)

- **VAE** : compresse l'image de 256 × 256 × 3 en 32 × 32 × 4, soit 48 fois moins de valeurs (pertes L1, perceptuelle LPIPS et PatchGAN). Reconstruction : PSNR de 26,8 dB sur 16 photos de validation
- **U-Net** : 142,6 M de paramètres, self-attention et cross-attention vers les mots de la description
- **Entraînement** : 150 000 steps sur 2 GPU, environ 17 h, pondération Min-SNR et moyenne glissante des poids (EMA)
- **Génération** : 25 étapes (DPM-Solver++), avec guidance sans classifieur :

$$\hat{\epsilon} = \epsilon_{\mathrm{sans}} + w \left(\epsilon_{\mathrm{texte}} - \epsilon_{\mathrm{sans}}\right)$$

---

## Résultats

Tous les scores sont calculés sur les 50 espèces jamais vues.

### Captioner

![CIDEr-D des captioners](figures/captioners.png)

| Modèle | Glouton | Beam search (5) | Beam search + tri CLIP |
|---|---|---|---|
| CNN + LSTM | 0,458 | **0,751** | 0,669 |
| CNN + Transformer | 0,520 | 0,740 | 0,643 |
| Transformer + SCST (CIDEr) | **0,744** | 0,747 | 0,648 |
| Transformer + SCST (CIDEr + CLIP) | 0,737 | 0,738 | **0,688** |

- **Le SCST améliore nettement le décodage glouton**, bien plus rapide, qui atteint alors le niveau du beam search.
- **Le Transformer ne bat pas clairement le LSTM.** Avec beam search, les quatre modèles plafonnent autour de 0,75. En glouton, son avance (0,520 contre 0,458) n'est pas concluante : d'une époque à l'autre, le score de validation varie de 0,38 à 0,63, et chaque modèle n'a été entraîné qu'une fois.
- Le tri par CLIP fait baisser le CIDEr-D : il choisit la phrase la plus proche de l'image, pas la plus proche des formulations humaines habituelles.

**Ce que le score ne montre pas : des phrases presque toutes pareilles.** Elles convergent vers un seul moule, `this bird has wings that are … and has …`, et le score monte en même temps :

| Modèle et décodage | CIDEr-D | Phrases qui commencent ainsi | Phrases différentes pour 2 933 photos |
|---|---|---|---|
| LSTM, glouton | 0,458 | 22 % | 516 |
| Transformer, glouton | 0,520 | 48 % | 444 |
| LSTM, beam search | 0,751 | 84 % | 91 |
| Transformer, beam search | 0,740 | 94 % | 106 |
| Transformer + SCST (CIDEr), glouton | 0,744 | 100 % | 62 |
| Transformer + SCST (CIDEr + CLIP), glouton | 0,737 | 100 % | 86 |

C'est aussi, de loin, le début de phrase le plus fréquent dans les descriptions humaines (9 %, contre 2 % pour le suivant). Le CIDEr-D récompense donc en partie la formulation la plus courante du dataset, et pas seulement la précision de la description.

![Courbes d'entraînement des captioners et de la diffusion](figures/entrainement.png)

*1 et 2 : score sur les espèces de validation. 3 : avec le renforcement, les 5 phrases tirées pour une image reçoivent des récompenses de plus en plus proches. 4 : la perte de la diffusion baissait encore à l'arrêt.*

### Générateur

![Effet de la guidance](figures/guidance.png)

Une guidance plus forte suit mieux le texte. Le FID, lui, change peu entre 3 et 5, avec un minimum à 4 : c'est la valeur retenue, et le FID final est de **15,93** sur 10 000 images. Les courbes utilisent 3 000 images par réglage, d'où des FID un peu plus élevés.

**Les images suivent leur description presque aussi bien que de vraies photos**, d'après le juge : le score CLIP est de 46,0 dans les deux cas, et la bonne description est retrouvée parmi 100 pour 21,9 % des images générées, contre 23,7 % des vraies photos.

**Par rapport aux modèles publiés.** Sur CUB, les GAN spécialisés publient un FID de 24,0 (AttnGAN), 16,1 (DM-GAN) ou 14,8 (DF-GAN), et VQ-Diffusion, un autre modèle de diffusion, 13,0 ou 11,9 selon sa taille. Le nôtre se situe donc au niveau de ces GAN, mais derrière VQ-Diffusion. C'est un ordre de grandeur, pas un classement : le nombre d'images et le code de calcul diffèrent d'un article à l'autre.

**Aucune copie de l'entraînement détectée.** Le modèle a vu chaque photo environ 1 100 fois, la question se pose donc. Pour 128 images générées, on a cherché la photo d'entraînement la plus proche, pixel à pixel (en 32 × 32, miroir compris). La corrélation maximale est de 0,86 (médiane 0,67), contre 0,89 (médiane 0,59) pour de vraies photos que le modèle n'a jamais vues.

![Huit images générées par le modèle final, avec leur description](figures/generations.jpg)

*Modèle final, guidance 4 : les 8 premières descriptions d'un tirage au hasard dans le test, sans tri des images. Les couleurs sont bien suivies, mais certaines anatomies restent fausses (becs, pattes). Les descriptions sont humaines ; « … » signale une phrase coupée.*

### Boucle complète

500 images de test, guidance 4. Un score seul ne dit pas grand-chose. On l'encadre donc, avec les mêmes juges, par ce qu'obtiennent deux oiseaux d'espèces différentes et deux photos de la même espèce.

| Mesure | Autre espèce | Boucle, phrase humaine | Boucle, phrase générée | Même espèce |
|---|---|---|---|---|
| Similarité (CLIP juge) | 0,167 | 0,496 | **0,542** | 0,662 |
| Accord des 312 attributs | 74,6 % | 83,1 % | **84,8 %** | 86,2 % |
| Accord des attributs de couleur | 77,4 % | 85,8 % | **87,5 %** | 87,6 % |
| Espèce retrouvée | 2 % (hasard) | 19,6 % | **22,6 %** | 80,2 % |
| Photo d'origine dans le top 10 sur 2 933 | 0,3 % (hasard) | 5,8 % | **7,8 %** | non mesuré |

*Espèce retrouvée : la photo du test la plus proche de l'image redessinée, hors photo d'origine, est de la même espèce. Phrase humaine : la première des 10 descriptions.*

- **La couleur passe, l'espèce se perd.** Pour la couleur, l'image redessinée est aussi proche de l'original qu'une autre photo de la même espèce. Mais elle ne mène à la bonne espèce que dans 22,6 % des cas, contre 80,2 % pour une vraie photo.
- **C'est bien la phrase qui transmet l'information.** Si on compare la photo à l'image redessinée pour un oiseau d'une autre espèce, la similarité tombe de 0,625 à 0,218 et l'accord des couleurs de 90,4 % à 80,5 % (64 images enregistrées, 7 espèces).
- **Un accord de 85 % n'a rien d'impressionnant en soi.** Répondre toujours les attributs les plus courants, sans regarder l'image, donne déjà 81,4 %.
- **La compression n'est pas en cause.** Un simple aller-retour dans le VAE garde une similarité de 0,918 et la bonne espèce dans 74,5 % des cas (200 images).
- **Les phrases générées font un peu mieux que les phrases humaines.** L'écart est net pour la similarité (+0,045, intervalle à 95 % de 0,021 à 0,071, bootstrap par espèce) et pour les attributs, mais pas pour l'espèce (test de McNemar, p = 0,21). Une explication possible, non vérifiée : la phrase générée est choisie par CLIP-CUB parmi 5 candidates, et la diffusion lit justement le texte à travers CLIP-CUB.

![Un exemple par espèce : la photo, la phrase générée et l'image redessinée](figures/boucle_par_espece.jpg)

*En haut la photo, en bas l'image redessinée à partir de la phrase. Pour ne pas choisir les plus belles, on montre, parmi les 64 exemples enregistrés (7 espèces), celui dont la similarité selon le juge est médiane pour son espèce. Photos : CUB-200-2011, droits réservés à leurs auteurs, reproduites à titre d'illustration.*

**La boucle garde ce que la phrase dit et invente le reste.** L'albatros brun en vol devient ainsi un oiseau brun posé sur l'eau. Elle réussit surtout quand la couleur suffit à reconnaître l'oiseau : l'espèce est retrouvée pour les 13 Indigo Bunting, tout bleus, et les 11 Western Gull, blancs et gris. À l'inverse, 14 espèces sur 50 ne sont jamais retrouvées.

### Limites

- **Des phrases trop uniformes** : les 500 descriptions de la boucle commencent toutes par `this bird has wings that are`, avec seulement 142 phrases différentes. Elles ne citent que deux ou trois traits de l'oiseau, ce qui limite ce que la boucle peut conserver.
- **Des juges moyens** : sur les espèces jamais vues, le classifieur d'attributs n'a qu'une précision moyenne (mAP) de 31 %. Ces mesures servent à comparer, pas à noter dans l'absolu.
- **Un seul entraînement par modèle** : l'effet du hasard de l'initialisation n'est pas mesuré.
- La guidance a été choisie sur 3 000 descriptions du test, ce qui avantage un peu le FID final.
- L'effet du tri par CLIP sur la boucle n'a pas été mesuré séparément.
- Une partie des images de CUB figure aussi dans ImageNet, qui a servi à pré-entraîner les CNN.

**Pistes** : récompenser les phrases qui permettent de retrouver leur image, pour casser ce moule ; combiner plusieurs descriptions ; donner aussi les attributs au générateur.

---

## Contenu du dépôt

```
boucle-image-texte-image/
├── cubloop/            # bibliothèque : données, modèles, diffusion, métriques, pipeline
│   ├── data/           # préparation de CUB, vocabulaire, datasets PyTorch
│   ├── models/         # CLIP-CUB, captioners, VAE, U-Net, décodage
│   ├── metrics/        # CIDEr-D, BLEU, ROUGE-L, FID, R-précision
│   ├── diffusion.py    # bruitage, Min-SNR, guidance, DDIM et DPM-Solver++
│   └── pipeline.py     # la boucle complète
├── scripts/            # un script par étape (entraînement, évaluation, contrôles)
├── notebooks/          # un notebook Kaggle par étape
├── tests/              # test de bout en bout sans GPU, vérification des métriques
├── resultats/          # scores en CSV
└── figures/
```

---

## Reproduire les résultats

Prévu pour **Kaggle** (GPU T4 x2, Internet activé). Ajouter en input une copie de ce dépôt et [ce dataset CUB-200-2011](https://www.kaggle.com/datasets/wenewone/cub2002011), qui contient aussi les descriptions et la liste des 50 espèces de test, puis lancer les notebooks dans l'ordre. Chaque notebook retrouve les sorties des étapes précédentes ajoutées en input.

| Étape | Notebook | Contenu |
|---|---|---|
| 0 | `00_preparer_donnees` | recadrage, vocabulaire, découpage (CPU) |
| 1 | `01_clip_vae_evaluateurs` | CLIP-CUB, CLIP juge, classifieur d'attributs, VAE |
| 2 | `02_captioners` | Transformer et LSTM |
| 3 | `03_diffusion` | U-Net de diffusion, en plusieurs sessions |
| 4 | `04_scst` | renforcement du captioner |
| 5 | `05_evaluation_boucle` | évaluation, boucle complète et contrôles |

Compter environ 27 h de GPU T4 x2 : 8 h pour les étapes 0 à 2, 17 h pour la diffusion, 1 h 20 pour le renforcement et un peu plus d'1 h pour l'évaluation. Les entraînements s'arrêtent seuls avant la limite de 12 h de Kaggle et reprennent à la session suivante. Les poids ne sont pas versionnés ici en raison de leur taille (plusieurs Go).

### Tester sans GPU

```bash
pip install -r requirements.txt
bash tests/smoke_test.sh
```

Le test fabrique un faux CUB de 240 images et lance chaque étape en version minuscule, en une dizaine de minutes sur 2 cœurs. Il vérifie que tout tourne, pas la qualité.

Un second test, `tests/test_metriques.py`, compare BLEU, ROUGE-L et CIDEr-D, réécrits pour le projet, à l'implémentation de référence `pycocoevalcap` : les valeurs sont identiques. GitHub relance les deux tests à chaque modification du code.

---

## Technologies

- **Python** : PyTorch (DDP, demi-précision), timm, torchmetrics, LPIPS, scikit-learn, Matplotlib
- **Kaggle** (2 GPU NVIDIA T4)

---

## Auteurs

- **Marouane Rida Zaki**
- **Mohammed-Amine Chnidguira** · [LinkedIn](https://www.linkedin.com/in/mohammed-amine-chnidguira-57215a244/) · [GitHub](https://github.com/1MedAmine)
- **Mohamed Amine El Ouerzli**

Master 2 Mathématiques et Applications, parcours IMSD · Université de Lorraine, Nancy

---

## Références

- C. Wah et al., *The Caltech-UCSD Birds-200-2011 Dataset*, 2011.
- S. Reed et al., *Learning Deep Representations of Fine-Grained Visual Descriptions*, CVPR 2016.
- K. Xu et al., *Show, Attend and Tell*, ICML 2015.
- S. Rennie et al., *Self-Critical Sequence Training for Image Captioning*, CVPR 2017.
- A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021.
- R. Rombach et al., *High-Resolution Image Synthesis with Latent Diffusion Models*, CVPR 2022.
- FID publiés sur CUB : S. Gu et al., [*Vector Quantized Diffusion Model for Text-to-Image Synthesis*](https://arxiv.org/abs/2111.14822), CVPR 2022, tableau 1.
