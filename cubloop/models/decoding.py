"""Décodage générique pour les deux captioners : glouton, échantillonnage (SCST) et beam search."""

import torch

PAD, BOS, EOS = 0, 1, 2


def _forbid(logp, unk=None):
    logp[:, PAD] = float("-inf")
    logp[:, BOS] = float("-inf")
    if unk is not None:
        logp[:, unk] = float("-inf")
    return logp


@torch.no_grad()
def greedy_decode(model, images, max_len, enc=None, forbid_unk=True):
    enc = model.encode(images) if enc is None else enc
    state = model.init_state(enc)
    B = enc["memory"].size(0)
    device = enc["memory"].device
    seqs = torch.full((B, 1), BOS, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        logp, state = model.step(state, seqs)
        logp = _forbid(logp, 3 if forbid_unk else None)
        tok = logp.argmax(-1)
        tok = torch.where(finished, torch.full_like(tok, PAD), tok)
        seqs = torch.cat([seqs, tok[:, None]], 1)
        finished |= tok.eq(EOS)
        if finished.all():
            break
    return seqs[:, 1:]


@torch.no_grad()
def sample_decode(model, enc, n, max_len, temperature=1.0, forbid_unk=True):
    """n descriptions échantillonnées par image. Retourne (B*n, T) sans <bos>, <eos> inclus, <pad> après."""
    enc = model.expand_enc(enc, n)
    state = model.init_state(enc)
    B = enc["memory"].size(0)
    device = enc["memory"].device
    seqs = torch.full((B, 1), BOS, dtype=torch.long, device=device)
    finished = torch.zeros(B, dtype=torch.bool, device=device)
    for _ in range(max_len - 1):
        logp, state = model.step(state, seqs)
        logp = _forbid(logp, 3 if forbid_unk else None)
        probs = torch.softmax(logp / temperature, dim=-1)
        tok = torch.multinomial(probs, 1).squeeze(1)
        tok = torch.where(finished, torch.full_like(tok, PAD), tok)
        seqs = torch.cat([seqs, tok[:, None]], 1)
        finished |= tok.eq(EOS)
        if finished.all():
            break
    return seqs[:, 1:]


@torch.no_grad()
def beam_search(model, images, beam=5, max_len=32, length_penalty=0.6, enc=None, forbid_unk=True):
    """Beam search par lot. Retourne (seqs (B, K, T) sans <bos>, scores normalisés (B, K)), triés par score."""
    enc = model.encode(images) if enc is None else enc
    B = enc["memory"].size(0)
    K = beam
    device = enc["memory"].device
    state = model.init_state(model.expand_enc(enc, K))
    seqs = torch.full((B * K, 1), BOS, dtype=torch.long, device=device)
    scores = torch.zeros(B, K, device=device)
    scores[:, 1:] = float("-inf")      # au départ, un seul faisceau actif par image
    finished = torch.zeros(B * K, dtype=torch.bool, device=device)
    base = (torch.arange(B, device=device) * K).unsqueeze(1)
    for _ in range(max_len - 1):
        logp, state = model.step(state, seqs)
        V = logp.size(1)
        logp = _forbid(logp, 3 if forbid_unk else None)
        # un faisceau terminé ne peut que continuer avec <pad>, sans coût
        logp[finished] = float("-inf")
        logp[finished, PAD] = 0.0
        cand = (scores.view(B * K, 1) + logp).view(B, K * V)
        top_scores, top_idx = cand.topk(K, dim=1)
        beam_idx = torch.div(top_idx, V, rounding_mode="floor")
        tok = top_idx % V
        sel = (base + beam_idx).view(-1)
        seqs = torch.cat([seqs.index_select(0, sel), tok.view(-1, 1)], 1)
        state = model.reorder_state(state, sel)
        finished = finished.index_select(0, sel) | tok.view(-1).eq(EOS)
        scores = top_scores
        if finished.all():
            break
    out = seqs[:, 1:].view(B, K, -1)
    lengths = (out.ne(PAD)).sum(-1).clamp(min=1).float()
    norm = scores / lengths.pow(length_penalty) if length_penalty > 0 else scores
    order = norm.argsort(dim=1, descending=True)
    out = torch.gather(out, 1, order.unsqueeze(-1).expand_as(out))
    norm = torch.gather(norm, 1, order)
    return out, norm


def seqs_to_tokens_in(seqs):
    """Séquence générée (sans <bos>) -> entrée du décodeur ([<bos>] + seq[:-1]) et masque des cibles."""
    B = seqs.size(0)
    bos = torch.full((B, 1), BOS, dtype=seqs.dtype, device=seqs.device)
    tokens_in = torch.cat([bos, seqs[:, :-1]], 1)
    mask = seqs.ne(PAD)
    return tokens_in, mask


def to_clip_tokens(seqs, max_len):
    """Séquence générée -> format attendu par CLIP-CUB : [<bos>] + mots + [<eos>] + <pad>."""
    out = torch.full((seqs.size(0), max_len), PAD, dtype=torch.long, device=seqs.device)
    out[:, 0] = BOS
    for i in range(seqs.size(0)):
        words = []
        for t in seqs[i].tolist():
            if t == EOS or t == PAD:
                break
            words.append(t)
        words = words[: max_len - 2]
        if words:
            out[i, 1:1 + len(words)] = torch.tensor(words, device=seqs.device)
        out[i, 1 + len(words)] = EOS
    return out
