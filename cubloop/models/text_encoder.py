"""Encodeurs de texte.

- TransformerTextEncoder : encodeur Transformer (comme BERT, entraîné de zéro sur CUB). Il sert
  à CLIP-CUB, puis, gelé, à conditionner le U-Net de diffusion par cross-attention.
- GRUTextEncoder : BiGRU, pour le CLIP « juge » (architecture différente, utilisé seulement pour
  évaluer, afin de ne pas noter la boucle avec le modèle qui a servi au rerank).
"""

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD = 0


class TransformerTextEncoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_layers=6, n_heads=8, ff_mult=4, max_len=32, dropout=0.1):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * ff_mult, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d_model)
        self.out_dim = d_model
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.01)
        with torch.no_grad():
            self.tok.weight[PAD].zero_()

    def forward(self, tokens):
        """tokens (B, L) -> (features (B, L, d), pooled (B, d) au token <eos>, mask valide (B, L))."""
        pad = tokens.eq(PAD)
        x = self.tok(tokens) + self.pos[:, : tokens.size(1)]
        x = self.encoder(x, src_key_padding_mask=pad)
        x = self.ln(x)
        valid = ~pad
        eos_idx = (valid.sum(1) - 1).clamp(min=0)
        pooled = x[torch.arange(x.size(0), device=x.device), eos_idx]
        return x, pooled, valid


class GRUTextEncoder(nn.Module):
    def __init__(self, vocab_size, d_emb=300, hidden=512, n_layers=2, dropout=0.2):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d_emb, padding_idx=PAD)
        self.gru = nn.GRU(d_emb, hidden // 2, n_layers, batch_first=True, bidirectional=True,
                          dropout=dropout if n_layers > 1 else 0.0)
        self.out_dim = hidden

    def forward(self, tokens):
        valid = tokens.ne(PAD)
        lengths = valid.sum(1).clamp(min=1)
        x = self.emb(tokens)
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=tokens.size(1))
        pooled = (out * valid.unsqueeze(-1)).sum(1) / lengths.unsqueeze(-1).to(out.dtype)
        return out, pooled, valid
