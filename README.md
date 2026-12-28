# Boucle image → texte → image (CUB-200-2011)

> **Projet 2 · Intelligence artificielle avancée · Master 2 IMSD**
> Université de Lorraine, Nancy · Année 2026-2027

Une photo d'oiseau est décrite par un modèle, puis un second modèle **redessine l'oiseau à partir de cette seule description**. On compare ensuite l'image de départ et l'image d'arrivée pour mesurer ce que le texte a conservé.

Le projet réunit un captioner **CNN + Transformer**, un **CLIP** entraîné sur CUB, du **renforcement (SCST)** et une **diffusion latente** de 142,6 M de paramètres. Seuls les CNN partent de poids ImageNet, tout le reste est entraîné from scratch sur deux GPU T4 (Kaggle).

![Architecture de la boucle](figures/architecture.png)

| Résultat, sur 50 espèces jamais vues | Score |
|---|---|
| Qualité des images générées (FID, 10 000 images) | **15,93** |
| Attributs de l'oiseau conservés par la boucle (sur 312) | **84,8 %** |
| CIDEr-D du captioner en décodage glouton, avant puis après SCST | **0,520 → 0,744** |

📊 **[Tableaux de résultats](resultats/)** · 📓 **[Notebooks Kaggle](notebooks/)** · 🧪 **[Tester sans GPU](#tester-sans-gpu)**

---

## Le problème

Passer d'une image à un texte, puis revenir à une image, oblige à maîtriser les deux sens de conversion. La boucle permet aussi de poser une question mesurable : **quelle information survit au passage par une phrase ?**

### Les données

**[CUB-200-2011](https://www.vision.caltech.edu/datasets/cub_200_2011/)**, avec les descriptions de Reed et al. (2016) :

- **Images** : 11 788 photos de 200 espèces d'oiseaux, recadrées autour de l'oiseau en 256 × 256
- **Descriptions** : 10 phrases écrites par des humains pour chaque photo
- **Attributs** : 312 (couleur des ailes, forme du bec, etc.)
- **Découpage standard** : 150 espèces pour l'entraînement, **50 espèces jamais vues** pour le test (2 933 images)

---

## Architecture

### 1. CLIP-CUB, le pont entre images et textes

Un EfficientNet-B0 et un Transformer placent images et phrases dans le même espace. L'apprentissage contrastif rapproche chaque image de sa description et l'éloigne des autres. CLIP-CUB guide la diffusion, participe à la récompense du SCST et trie les phrases et les images candidates.

Un **second CLIP, le juge** (ResNet-50 + GRU), est entraîné à part et ne sert qu'à noter. Le système n'est donc pas évalué par un modèle qui a servi à le construire.

### 2. Le captioner (image → texte)

- **Encodeur** : EfficientNet-B3, qui donne 64 vecteurs, un par zone de l'image, puis 3 couches de Transformer
- **Décodeur** : 6 couches de type GPT, avec attention masquée sur les mots déjà écrits et cross-attention sur les zones de l'image
- **Baseline** : CNN + LSTM avec attention (Show, Attend and Tell)

**Renforcement (SCST).** Entraîné mot par mot, le modèle est pourtant jugé sur la phrase entière. Avec le SCST, il génère 5 phrases, chacune reçoit une récompense, et celles qui dépassent la moyenne deviennent plus probables :

$$\nabla_\theta L = -\left(r(w^s) - b\right) \nabla_\theta \log p_\theta(w^s)$$

Deux récompenses sont comparées : CIDEr-D seul, puis CIDEr-D + 5 × similarité CLIP-CUB.

### 3. La diffusion latente (texte → image)

- **VAE** : compresse l'image de 256 × 256 × 3 en 32 × 32 × 4, soit 48 fois moins de valeurs
- **U-Net** : 142,6 M de paramètres, self-attention et cross-attention vers les mots de la description
- **Entraînement** : 150 000 steps sur 2 GPU, environ 17 h, pondération Min-SNR et moyenne glissante des poids (EMA)
- **Génération** : 25 étapes (DPM-Solver++), avec guidance sans classifieur :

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

- **Le SCST est le vrai gain** : le décodage glouton, bien plus rapide, atteint le niveau du beam search.
- **Le Transformer ne bat pas le LSTM avec beam search** (0,740 contre 0,751). Les descriptions de CUB sont courtes et répétitives, et les quatre modèles plafonnent autour de 0,75.
- Le tri par CLIP fait baisser le CIDEr-D : il choisit la phrase la plus proche de l'image, pas la plus proche des formulations humaines habituelles.

### Générateur

![Effet de la guidance](figures/guidance.png)

Une guidance plus forte suit mieux le texte, mais dégrade le réalisme au-delà de 4. Avec 4, le FID final est de **15,93** sur 10 000 images. Les courbes utilisent 3 000 images par réglage, d'où des FID un peu plus élevés.

![Images générées](figures/generations_100k.jpg)

*Images générées pendant l'entraînement, à 100 000 steps sur 150 000. Certaines anatomies sont encore fausses (troisième oiseau de la seconde ligne).*

### Boucle complète

500 images de test, guidance 4. On refait la même mesure en partant d'une description humaine.

| Mesure | Description générée | Description humaine |
|---|---|---|
| Similarité entrée / sortie (CLIP juge) | **0,542** | 0,496 |
| Accord des 312 attributs | **84,8 %** | 83,1 % |
| Accord des attributs de couleur | **87,5 %** | 85,8 % |
| Plus proche voisin de la même espèce (hasard : 2 %) | **22,6 %** | 19,6 % |
| Image d'origine dans le top 10 sur 2 933 (hasard : 0,34 %) | **7,8 %** | 5,8 % |

La boucle conserve bien les couleurs et l'allure générale, mais **pas l'individu exact**. Les descriptions générées font mieux que les humaines, notamment parce que le captioner et la diffusion partagent CLIP-CUB.

### Limites

- Une phrase courte est un résumé incomplet : c'est le goulot d'étranglement de la boucle.
- L'accord des attributs est à lire avec prudence, car beaucoup des 312 attributs sont absents chez la plupart des oiseaux.
- L'effet du tri par CLIP sur la boucle n'a pas été mesuré séparément.
- Une partie des images de CUB figure aussi dans ImageNet, qui a servi à pré-entraîner les CNN.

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
├── scripts/            # un script par étape (entraînement et évaluation)
├── notebooks/          # un notebook Kaggle par étape
├── tests/              # test de bout en bout sur un faux CUB, sans GPU
├── resultats/          # scores en CSV
└── figures/
```

---

## Reproduire les résultats

Prévu pour **Kaggle** (GPU T4 x2, Internet activé). Ajouter en input une copie de ce dépôt, CUB-200-2011 avec les descriptions de Reed et al., puis lancer les notebooks dans l'ordre. Chaque notebook retrouve les sorties des étapes précédentes ajoutées en input.

| Étape | Notebook | Contenu |
|---|---|---|
| 0 | `00_preparer_donnees` | recadrage, vocabulaire, découpage (CPU) |
| 1 | `01_clip_vae_evaluateurs` | CLIP-CUB, CLIP juge, classifieur d'attributs, VAE |
| 2 | `02_captioners` | Transformer et LSTM |
| 3 | `03_diffusion` | U-Net de diffusion, en plusieurs sessions |
| 4 | `04_scst` | renforcement du captioner |
| 5 | `05_evaluation_boucle` | évaluation et boucle complète |

Les entraînements s'arrêtent seuls avant la limite de 12 h de Kaggle et reprennent à la session suivante. Les poids ne sont pas versionnés ici en raison de leur taille (plusieurs Go).

### Tester sans GPU

```bash
pip install torch torchvision scikit-learn matplotlib
pip install -r requirements.txt
bash tests/smoke_test.sh
```

Le test fabrique un faux CUB de 240 images et lance chaque étape en version minuscule. Il vérifie que tout tourne, pas la qualité.

---

## Technologies

- **Python** : PyTorch (DDP, demi-précision), timm, torchmetrics, LPIPS, scikit-learn, Matplotlib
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
