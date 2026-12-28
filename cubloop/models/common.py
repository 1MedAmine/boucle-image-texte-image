"""Briques communes : normalisation des images, backbones CNN timm."""

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class ImageNetNorm(nn.Module):
    """uint8 [0, 255] ou float [0, 1] -> normalisé ImageNet (pour les CNN pré-entraînés)."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.float() / 255.0
        return (x - self.mean) / self.std


def u8_to_pm1(x):
    """uint8 [0, 255] -> float [-1, 1] (entrée du VAE)."""
    return x.float() / 127.5 - 1.0


def pm1_to_u8(x):
    return ((x.float().clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)


def create_backbone(name, pretrained=True, drop_path=0.0, global_pool=""):
    """Backbone timm sans tête de classification. global_pool='' garde la carte spatiale."""
    import timm
    kwargs = {"pretrained": pretrained, "num_classes": 0, "global_pool": global_pool}
    if drop_path and drop_path > 0:
        kwargs["drop_path_rate"] = drop_path
    try:
        return timm.create_model(name, **kwargs)
    except Exception as e:  # pas d'internet : on prévient clairement
        if pretrained:
            raise RuntimeError(
                f"Téléchargement des poids pré-entraînés de {name} impossible ({e}). "
                "Sur Kaggle, active Internet dans les paramètres du notebook.") from e
        raise


def resize_pos_embed(pos, new_hw):
    """Interpole un embedding de position 2D (1, h*w, d) vers une autre taille de grille."""
    n, d = pos.shape[1], pos.shape[2]
    old = int(round(n ** 0.5))
    if old * old != n or (old, old) == tuple(new_hw):
        return pos
    grid = pos.reshape(1, old, old, d).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=new_hw, mode="bicubic", align_corners=False)
    return grid.permute(0, 2, 3, 1).reshape(1, new_hw[0] * new_hw[1], d)
