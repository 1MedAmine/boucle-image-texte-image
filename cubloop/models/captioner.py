"""Captioners image -> texte.

1. TransformerCaptioner (modèle principal, « CNN + LLM ») :
   EfficientNet-B3 -> grille 8x8 de « mots visuels » -> 3 couches d'encodeur Transformer
   -> décodeur type GPT (attention masquée + cross-attention), embeddings d'entrée et de sortie liés.
2. LSTMCaptioner (baseline, Show, Attend and Tell) :
   même CNN -> LSTM avec attention douce additive et porte beta.

Les deux exposent la même interface, utilisée par le beam search et l'échantillonnage du SCST :
    encode(images) -> enc ; expand_enc(enc, k) ; forward_from_enc(enc, tokens_in) -> logits
    init_state(enc) ; step(state, prefix) -> (log-probas du prochain mot, state) ; reorder_state(state, idx)
Les deux ont aussi une tête auxiliaire qui prédit les 312 attributs de CUB (apprentissage multi-tâche).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import ImageNetNorm, create_backbone, resize_pos_embed

PAD, BOS, EOS = 0, 1, 2


def default_captioner_config(arch="transformer"):
    if arch == "transformer":
        return {"arch": "transformer", "backbone": "efficientnet_b3", "d_model": 512, "enc_layers": 3,
                "dec_layers": 6, "n_heads": 8, "ff_mult": 4, "dropout": 0.1, "drop_path": 0.1, "grid": 8,
                "n_attrs": 312}
    return {"arch": "lstm", "backbone": "efficientnet_b3", "d_emb": 512, "d_hidden": 512, "d_att": 512,
            "dropout": 0.5, "drop_path": 0.1, "n_attrs": 312}


class GridEncoder(nn.Module):
    def __init__(self, backbone, pretrained, d_model, n_layers, n_heads, ff_mult, dropout, grid, drop_path):
        super().__init__()
        self.norm = ImageNetNorm()
        self.cnn = create_backbone(backbone, pretrained=pretrained, drop_path=drop_path, global_pool="")
        self.feat_dim = self.cnn.num_features
        self.proj = nn.Linear(self.feat_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, grid * grid, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.ln_in = nn.LayerNorm(d_model)
        if n_layers > 0:
            layer = nn.TransformerEncoderLayer(d_model, n_heads, d_model * ff_mult, dropout,
                                               activation="gelu", batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        else:
            self.enc = None
        self.ln = nn.LayerNorm(d_model)

    def cnn_features(self, images):
        return self.cnn.forward_features(self.norm(images))

    def forward(self, images, cnn_feats=None):
        f = self.cnn_features(images) if cnn_feats is None else cnn_feats
        B, C, h, w = f.shape
        pooled = f.float().mean((2, 3))
        t = self.proj(f.flatten(2).transpose(1, 2))
        t = self.ln_in(t + resize_pos_embed(self.pos, (h, w)))
        if self.enc is not None:
            t = self.enc(t)
        return self.ln(t), pooled


class GPTDecoder(nn.Module):
    def __init__(self, vocab_size, d_model, n_layers, n_heads, ff_mult, max_len, dropout):
        super().__init__()
        self.tok = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        layer = nn.TransformerDecoderLayer(d_model, n_heads, d_model * ff_mult, dropout,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.dec = nn.TransformerDecoder(layer, n_layers)
        self.ln = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.tok.weight, std=0.02)
        nn.init.normal_(self.pos, std=0.01)
        with torch.no_grad():
            self.tok.weight[PAD].zero_()

    def forward(self, tokens, memory, pad_mask=True):
        T = tokens.size(1)
        x = self.drop(self.tok(tokens) + self.pos[:, :T])
        causal = torch.triu(torch.ones(T, T, dtype=torch.bool, device=tokens.device), diagonal=1)
        key_pad = tokens.eq(PAD) if pad_mask else None
        h = self.dec(x, memory, tgt_mask=causal, tgt_key_padding_mask=key_pad)
        h = self.ln(h)
        return h @ self.tok.weight.t()   # poids liés : embedding d'entrée = projection de sortie


class TransformerCaptioner(nn.Module):
    def __init__(self, vocab_size, max_len, cfg, pretrained=True):
        super().__init__()
        self.cfg = dict(cfg)
        self.max_len = max_len
        self.encoder = GridEncoder(cfg["backbone"], pretrained, cfg["d_model"], cfg["enc_layers"], cfg["n_heads"],
                                   cfg["ff_mult"], cfg["dropout"], cfg["grid"], cfg.get("drop_path", 0.0))
        self.decoder = GPTDecoder(vocab_size, cfg["d_model"], cfg["dec_layers"], cfg["n_heads"], cfg["ff_mult"],
                                  max_len, cfg["dropout"])
        n_attrs = cfg.get("n_attrs", 0)
        self.attr_head = nn.Linear(self.encoder.feat_dim, n_attrs) if n_attrs else None

    # --- interface commune
    def encode(self, images, cnn_feats=None):
        memory, pooled = self.encoder(images, cnn_feats)
        return {"memory": memory, "pooled": pooled}

    def cnn_parameters(self):
        return self.encoder.cnn.parameters()

    def cnn_features(self, images):
        return self.encoder.cnn_features(images)

    def expand_enc(self, enc, k):
        return {key: v.repeat_interleave(k, dim=0) for key, v in enc.items()}

    def forward_from_enc(self, enc, tokens_in):
        return self.decoder(tokens_in, enc["memory"])

    def forward(self, images, tokens_in):
        enc = self.encode(images)
        logits = self.forward_from_enc(enc, tokens_in)
        attr_logits = self.attr_head(enc["pooled"]) if self.attr_head is not None else None
        return {"logits": logits, "attr_logits": attr_logits}

    def init_state(self, enc):
        return {"memory": enc["memory"]}

    def step(self, state, prefix):
        logits = self.decoder(prefix, state["memory"], pad_mask=False)[:, -1]
        return F.log_softmax(logits.float(), dim=-1), state

    def reorder_state(self, state, idx):
        return {k: v.index_select(0, idx) for k, v in state.items()}


class LSTMCaptioner(nn.Module):
    """Show, Attend and Tell (Xu et al., 2015) : LSTM + attention douce sur la grille du CNN."""

    def __init__(self, vocab_size, max_len, cfg, pretrained=True):
        super().__init__()
        self.cfg = dict(cfg)
        self.max_len = max_len
        self.norm = ImageNetNorm()
        self.cnn = create_backbone(cfg["backbone"], pretrained=pretrained, drop_path=cfg.get("drop_path", 0.0),
                                   global_pool="")
        C = self.cnn.num_features
        H, E, A = cfg["d_hidden"], cfg["d_emb"], cfg["d_att"]
        self.feat_proj = nn.Linear(C, H)
        self.emb = nn.Embedding(vocab_size, E, padding_idx=PAD)
        self.att_feat = nn.Linear(H, A)
        self.att_hid = nn.Linear(H, A)
        self.att_out = nn.Linear(A, 1)
        self.init_h = nn.Linear(H, H)
        self.init_c = nn.Linear(H, H)
        self.f_beta = nn.Linear(H, H)
        self.lstm = nn.LSTMCell(E + H, H)
        self.drop = nn.Dropout(cfg["dropout"])
        self.out = nn.Linear(H, vocab_size)
        n_attrs = cfg.get("n_attrs", 0)
        self.attr_head = nn.Linear(C, n_attrs) if n_attrs else None

    def cnn_parameters(self):
        return self.cnn.parameters()

    def cnn_features(self, images):
        return self.cnn.forward_features(self.norm(images))

    def encode(self, images, cnn_feats=None):
        f = self.cnn.forward_features(self.norm(images)) if cnn_feats is None else cnn_feats
        pooled = f.float().mean((2, 3))
        feats = self.feat_proj(f.flatten(2).transpose(1, 2))
        return {"memory": feats, "pooled": pooled}

    def expand_enc(self, enc, k):
        return {key: v.repeat_interleave(k, dim=0) for key, v in enc.items()}

    def init_state(self, enc):
        mem = enc["memory"]
        mean = mem.mean(1)
        return {"memory": mem, "att_feat": self.att_feat(mem), "h": torch.tanh(self.init_h(mean)),
                "c": torch.tanh(self.init_c(mean))}

    def _cell(self, state, token):
        h, c, mem = state["h"], state["c"], state["memory"]
        e = self.att_out(torch.tanh(state["att_feat"] + self.att_hid(h).unsqueeze(1))).squeeze(-1)
        alpha = torch.softmax(e.float(), dim=1).to(mem.dtype)
        ctx = (alpha.unsqueeze(-1) * mem).sum(1)
        ctx = torch.sigmoid(self.f_beta(h)) * ctx
        x = torch.cat([self.emb(token), ctx], dim=1)
        h, c = self.lstm(x.to(h.dtype), (h, c))
        logits = self.out(self.drop(h))
        new_state = dict(state)
        new_state["h"], new_state["c"] = h, c
        return logits, alpha, new_state

    def forward_from_enc(self, enc, tokens_in, return_alphas=False):
        state = self.init_state(enc)
        logits, alphas = [], []
        for t in range(tokens_in.size(1)):
            lg, al, state = self._cell(state, tokens_in[:, t])
            logits.append(lg)
            alphas.append(al)
        logits = torch.stack(logits, 1)
        if return_alphas:
            return logits, torch.stack(alphas, 1)
        return logits

    def forward(self, images, tokens_in):
        enc = self.encode(images)
        logits, alphas = self.forward_from_enc(enc, tokens_in, return_alphas=True)
        attr_logits = self.attr_head(enc["pooled"]) if self.attr_head is not None else None
        return {"logits": logits, "attr_logits": attr_logits, "alphas": alphas}

    def step(self, state, prefix):
        logits, _, state = self._cell(state, prefix[:, -1])
        return F.log_softmax(logits.float(), dim=-1), state

    def reorder_state(self, state, idx):
        return {k: v.index_select(0, idx) for k, v in state.items()}


def build_captioner(vocab_size, max_len, cfg, pretrained=True):
    if cfg["arch"] == "transformer":
        return TransformerCaptioner(vocab_size, max_len, cfg, pretrained)
    return LSTMCaptioner(vocab_size, max_len, cfg, pretrained)


def load_captioner(path, device):
    from ..utils.ckpt import load_checkpoint
    ck = load_checkpoint(path)
    model = build_captioner(ck["vocab_size"], ck["max_len"], ck["cfg"], pretrained=False)
    model.load_state_dict(ck["model"])
    model.vocab_fingerprint = ck.get("vocab_fingerprint")
    return model.to(device).eval()


def attr_loss(attr_logits, attrs, attr_w):
    """BCE pondérée par la certitude des annotateurs."""
    loss = F.binary_cross_entropy_with_logits(attr_logits.float(), attrs.float(), reduction="none")
    return (loss * attr_w).sum() / attr_w.sum().clamp(min=1.0)
