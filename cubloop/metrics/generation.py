"""Métriques du générateur : FID (torchmetrics), CLIP-score et R-precision (avec le CLIP juge)."""

import numpy as np
import torch


def make_fid(device):
    """FID Inception-v3 (2048 caractéristiques). Demande : pip install torch-fidelity (poids téléchargés une fois)."""
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
        fid = FrechetInceptionDistance(feature=2048, reset_real_features=False, normalize=False)
        return fid.to(device)
    except Exception as e:  # noqa: BLE001
        print(f"[FID désactivé] {e}\n -> pip install torchmetrics torch-fidelity (Internet activé sur Kaggle)")
        return None


def clip_score(img_emb, txt_emb):
    """100 x cosinus moyen entre chaque image générée et sa description (embeddings normalisés)."""
    return float((img_emb * txt_emb).sum(-1).clamp(min=0).mean().item() * 100)


def r_precision(img_emb, txt_emb, owner, n_candidates=100, seed=0, rounds=1):
    """Protocole AttnGAN : pour chaque image générée, sa vraie description parmi 99 descriptions d'autres images.
    owner[i] = image d'origine de la description i (pour ne pas tirer une autre description de la même image)."""
    rng = np.random.RandomState(seed)
    owner = np.asarray(owner)
    n = img_emb.size(0)
    hits = []
    for _ in range(rounds):
        for i in range(n):
            pool = np.nonzero(owner != owner[i])[0]
            neg = rng.choice(pool, size=min(n_candidates - 1, len(pool)), replace=False)
            cand = torch.cat([txt_emb[i:i + 1], txt_emb[torch.from_numpy(neg).to(txt_emb.device)]])
            s = cand @ img_emb[i]
            hits.append(float(s.argmax().item() == 0))
    return float(np.mean(hits) * 100)
