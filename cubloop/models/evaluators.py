"""Évaluateur indépendant : classifieur des 312 attributs de CUB (ResNet-50).

Il ne sert jamais à entraîner les autres modèles : c'est un instrument de mesure pour vérifier si l'image
régénérée garde les attributs de l'image d'entrée (couleur de la tête, des ailes, forme du bec...).
"""

import torch.nn as nn

from .common import ImageNetNorm, create_backbone


class AttributeClassifier(nn.Module):
    def __init__(self, backbone="resnet50", n_attrs=312, pretrained=True, drop=0.2):
        super().__init__()
        self.cfg = {"backbone": backbone, "n_attrs": n_attrs}
        self.norm = ImageNetNorm()
        self.backbone = create_backbone(backbone, pretrained=pretrained, global_pool="avg")
        self.head = nn.Sequential(nn.Dropout(drop), nn.Linear(self.backbone.num_features, n_attrs))

    def forward(self, images):
        return self.head(self.backbone(self.norm(images)))


def load_attr_classifier(path, device):
    from ..utils.ckpt import load_checkpoint
    ck = load_checkpoint(path)
    model = AttributeClassifier(ck["cfg"]["backbone"], ck["cfg"]["n_attrs"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.thresholds = ck.get("thresholds")
    return model.to(device).eval()
