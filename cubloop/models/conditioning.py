"""Conditionnement texte du U-Net : l'encodeur texte de CLIP-CUB, gelé (comme le CLIP de Stable Diffusion)."""

import torch
import torch.nn as nn

PAD, BOS, EOS = 0, 1, 2


class TextConditioner(nn.Module):
    def __init__(self, clip):
        super().__init__()
        self.clip = clip.eval()
        for p in self.clip.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def forward(self, tokens):
        """tokens (B, L) -> ctx (B, L, D) tokens du texte, mask (B, L) valides, pooled (B, E) embedding global."""
        emb, feats, valid = self.clip.encode_text(tokens, return_tokens=True)
        return {"ctx": feats, "mask": valid, "pooled": emb}

    @torch.no_grad()
    def null(self, batch_size, max_len, device):
        """Condition « vide » (description sans aucun mot) pour la guidance sans classifieur."""
        tokens = torch.full((1, max_len), PAD, dtype=torch.long, device=device)
        tokens[0, 0], tokens[0, 1] = BOS, EOS
        c = self.forward(tokens)
        return {k: v.expand(batch_size, *v.shape[1:]).contiguous() for k, v in c.items()}


def drop_condition(cond, null, p):
    """Remplace la condition par la condition vide avec probabilité p (entraînement de la CFG)."""
    if p <= 0:
        return cond
    B = cond["ctx"].size(0)
    drop = torch.rand(B, device=cond["ctx"].device) < p
    out = {}
    for k in cond:
        d = drop.view(B, *([1] * (cond[k].ndim - 1)))
        out[k] = torch.where(d, null[k][:B].to(cond[k].dtype), cond[k])
    return out
