"""cubloop : boucle image -> texte -> image sur CUB-200-2011.

Modules :
- data     : préparation de CUB (recadrage, légendes, vocabulaire, split) et datasets PyTorch
- models   : CLIP-CUB, captioners (mini-GPT et LSTM), VAE, U-Net de diffusion, évaluateurs
- metrics  : CIDEr-D, BLEU, ROUGE-L, FID
- utils    : DDP, checkpoints reprenables (limite 12 h Kaggle), EMA, divers
"""

__version__ = "1.0.0"
