"""CLIP-CUB : espace commun texte-image appris par contraste sur CUB.

Variantes :
- "main"  : EfficientNet-B0 (pré-entraîné ImageNet) + encodeur Transformer. Sert au conditionnement
            de la diffusion, à la récompense du SCST et au rerank.
- "judge" : ResNet-50 + BiGRU, entraîné avec une autre seed. Sert uniquement à l'évaluation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ImageNetNorm, create_backbone
from .text_encoder import GRUTextEncoder, TransformerTextEncoder

VARIANTS = {
    "main": {"image_backbone": "efficientnet_b0", "text": "transformer"},
    "judge": {"image_backbone": "resnet50", "text": "gru"},
}


def default_clip_config(variant="main"):
    cfg = {"variant": variant, "embed_dim": 512, "d_model": 512, "n_layers": 6, "n_heads": 8,
           "dropout": 0.1, "drop_path": 0.1, "init_temp": 0.07}
    cfg.update(VARIANTS[variant])
    return cfg


class CLIPCUB(nn.Module):
    def __init__(self, vocab_size, max_len, cfg, pretrained=True):
        super().__init__()
        self.cfg = dict(cfg)
        self.norm = ImageNetNorm()
        self.image_backbone = create_backbone(cfg["image_backbone"], pretrained=pretrained,
                                              drop_path=cfg.get("drop_path", 0.0), global_pool="avg")
        img_dim = self.image_backbone.num_features
        if cfg["text"] == "transformer":
            self.text_encoder = TransformerTextEncoder(vocab_size, cfg["d_model"], cfg["n_layers"], cfg["n_heads"],
                                                       max_len=max_len, dropout=cfg["dropout"])
        else:
            self.text_encoder = GRUTextEncoder(vocab_size, hidden=cfg["d_model"])
        self.img_proj = nn.Linear(img_dim, cfg["embed_dim"], bias=False)
        self.txt_proj = nn.Linear(self.text_encoder.out_dim, cfg["embed_dim"], bias=False)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1.0 / cfg.get("init_temp", 0.07))))

    def encode_image(self, images):
        f = self.image_backbone(self.norm(images))
        return F.normalize(self.img_proj(f).float(), dim=-1)

    def encode_text(self, tokens, return_tokens=False):
        feats, pooled, valid = self.text_encoder(tokens)
        emb = F.normalize(self.txt_proj(pooled).float(), dim=-1)
        if return_tokens:
            return emb, feats, valid
        return emb

    def scale(self):
        return self.logit_scale.exp().clamp(max=100.0)

    def forward(self, images, tokens):
        return self.encode_image(images), self.encode_text(tokens), self.scale()


def clip_loss(img_emb, txt_emb, scale, class_ids=None, alpha=0.0):
    """InfoNCE symétrique. Avec alpha > 0, une partie de la cible est répartie sur les paires de la
    même espèce : dans un batch, deux oiseaux de la même espèce ne sont pas de vrais négatifs."""
    logits = scale * img_emb @ txt_emb.t()
    n = logits.size(0)
    eye = torch.eye(n, device=logits.device, dtype=logits.dtype)
    if class_ids is None or alpha <= 0:
        targets = eye
    else:
        same = (class_ids[:, None] == class_ids[None, :]).to(logits.dtype)
        targets = (1 - alpha) * eye + alpha * same / same.sum(1, keepdim=True)
    loss_i = -(targets * logits.log_softmax(dim=1)).sum(1).mean()
    loss_t = -(targets.t() * logits.t().log_softmax(dim=1)).sum(1).mean()
    return 0.5 * (loss_i + loss_t)


@torch.no_grad()
def retrieval_metrics(img_emb, txt_emb, ks=(1, 5, 10)):
    """Recall@k image -> texte et texte -> image (une description par image, paires alignées)."""
    sims = img_emb @ txt_emb.t()
    n = sims.size(0)
    gt = torch.arange(n, device=sims.device)
    out = {}
    for name, s in (("i2t", sims), ("t2i", sims.t())):
        ranks = (s > s[gt, gt].unsqueeze(1)).sum(1)
        for k in ks:
            out[f"{name}_R@{k}"] = (ranks < k).float().mean().item() * 100
    out["mean_R@1"] = 0.5 * (out["i2t_R@1"] + out["t2i_R@1"])
    return out


def load_clip(path, device, pretrained=False):
    """Recharge un CLIP-CUB entraîné (les poids du backbone viennent du checkpoint)."""
    from ..utils.ckpt import load_checkpoint
    ck = load_checkpoint(path)
    model = CLIPCUB(ck["vocab_size"], ck["max_len"], ck["cfg"], pretrained=pretrained)
    model.load_state_dict(ck["model"])
    model.vocab_fingerprint = ck.get("vocab_fingerprint")
    return model.to(device).eval()
