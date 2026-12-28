"""U-Net de débruitage conditionné par le texte (comme Stable Diffusion, en plus petit).

- blocs résiduels (GroupNorm, SiLU) modulés par l'embedding du pas de temps (scale-shift, comme ADM)
- vecteur global du texte (embedding CLIP-CUB) ajouté à l'embedding du pas de temps
- blocs Transformer spatiaux : self-attention entre positions du latent, cross-attention vers les tokens
  du texte (avec masque de padding), feed-forward GEGLU
- connexions de saut entre l'encodeur et le décodeur (U-Net)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


def default_unet_config():
    return {"in_ch": 4, "base": 128, "mult": (1, 2, 3, 4), "num_res": 2, "attn_res": (16, 8, 4),
            "ctx_dim": 512, "pooled_dim": 512, "dim_head": 64, "depth": 1, "dropout": 0.1, "latent_size": 32}


def zero_module(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t.float()[:, None] * freqs[None]
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = F.pad(emb, (0, 1))
    return emb


def GN(c):
    return nn.GroupNorm(32, c, eps=1e-6)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout):
        super().__init__()
        self.norm1 = GN(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)
        self.norm2 = GN(cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = zero_module(nn.Conv2d(cout, cout, 3, padding=1))
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        h = self.conv2(self.drop(F.silu(h)))
        return self.skip(x) + h


class Attention(nn.Module):
    def __init__(self, dim, ctx_dim=None, heads=8, dim_head=64, dropout=0.0):
        super().__init__()
        inner = heads * dim_head
        ctx_dim = ctx_dim or dim
        self.heads = heads
        self.to_q = nn.Linear(dim, inner, bias=False)
        self.to_k = nn.Linear(ctx_dim, inner, bias=False)
        self.to_v = nn.Linear(ctx_dim, inner, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner, dim), nn.Dropout(dropout))

    def forward(self, x, ctx=None, mask=None):
        ctx = x if ctx is None else ctx
        B, N, _ = x.shape
        M = ctx.shape[1]
        q = self.to_q(x).view(B, N, self.heads, -1).transpose(1, 2)
        k = self.to_k(ctx).view(B, M, self.heads, -1).transpose(1, 2)
        v = self.to_v(ctx).view(B, M, self.heads, -1).transpose(1, 2)
        attn_mask = mask[:, None, None, :] if mask is not None else None   # True = token valide
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.to_out(out.transpose(1, 2).reshape(B, N, -1))


class GEGLU(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner = dim * mult
        self.proj = nn.Linear(dim, inner * 2)
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(inner, dim))

    def forward(self, x):
        a, gate = self.proj(x).chunk(2, dim=-1)
        return self.out(a * F.gelu(gate))


class TransformerBlock(nn.Module):
    def __init__(self, dim, ctx_dim, heads, dim_head, dropout):
        super().__init__()
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(dim), nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn1 = Attention(dim, None, heads, dim_head, dropout)
        self.attn2 = Attention(dim, ctx_dim, heads, dim_head, dropout)
        self.ff = GEGLU(dim, 4, dropout)

    def forward(self, x, ctx, mask):
        x = x + self.attn1(self.ln1(x))
        x = x + self.attn2(self.ln2(x), ctx, mask)
        return x + self.ff(self.ln3(x))


class SpatialTransformer(nn.Module):
    def __init__(self, ch, ctx_dim, heads, dim_head, depth=1, dropout=0.0):
        super().__init__()
        self.norm = GN(ch)
        self.proj_in = nn.Linear(ch, heads * dim_head)
        self.blocks = nn.ModuleList([TransformerBlock(heads * dim_head, ctx_dim, heads, dim_head, dropout)
                                     for _ in range(depth)])
        self.proj_out = zero_module(nn.Linear(heads * dim_head, ch))

    def forward(self, x, ctx, mask):
        B, C, H, W = x.shape
        h = self.proj_in(self.norm(x).flatten(2).transpose(1, 2))
        for blk in self.blocks:
            h = blk(h, ctx, mask)
        h = self.proj_out(h).transpose(1, 2).reshape(B, C, H, W)
        return x + h


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=1)

    def forward(self, x):
        return self.conv(x)


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class TimestepSequential(nn.ModuleList):
    def forward(self, x, emb, ctx, mask):
        for layer in self:
            if isinstance(layer, ResBlock):
                x = layer(x, emb)
            elif isinstance(layer, SpatialTransformer):
                x = layer(x, ctx, mask)
            else:
                x = layer(x)
        return x


class UNet(nn.Module):
    def __init__(self, cfg=None, grad_checkpointing=False):
        super().__init__()
        cfg = dict(default_unet_config(), **(cfg or {}))
        self.cfg = cfg
        base, mult, nres = cfg["base"], tuple(cfg["mult"]), cfg["num_res"]
        emb_dim = base * 4
        dh, ctx_dim, drop = cfg["dim_head"], cfg["ctx_dim"], cfg["dropout"]
        attn_res = set(cfg["attn_res"])
        self.grad_checkpointing = grad_checkpointing
        self.base = base
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.pool_mlp = nn.Sequential(nn.Linear(cfg["pooled_dim"], emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.conv_in = nn.Conv2d(cfg["in_ch"], base, 3, padding=1)

        def st(ch):
            return SpatialTransformer(ch, ctx_dim, max(1, ch // dh), dh, cfg["depth"])

        self.down = nn.ModuleList()
        chans = [base]
        ch, res = base, cfg["latent_size"]
        for level, m in enumerate(mult):
            for _ in range(nres):
                layers = [ResBlock(ch, base * m, emb_dim, drop)]
                ch = base * m
                if res in attn_res:
                    layers.append(st(ch))
                self.down.append(TimestepSequential(layers))
                chans.append(ch)
            if level != len(mult) - 1:
                self.down.append(TimestepSequential([Downsample(ch)]))
                chans.append(ch)
                res //= 2
        self.mid = TimestepSequential([ResBlock(ch, ch, emb_dim, drop), st(ch), ResBlock(ch, ch, emb_dim, drop)])
        self.up = nn.ModuleList()
        for level, m in reversed(list(enumerate(mult))):
            for i in range(nres + 1):
                layers = [ResBlock(ch + chans.pop(), base * m, emb_dim, drop)]
                ch = base * m
                if res in attn_res:
                    layers.append(st(ch))
                if level != 0 and i == nres:
                    layers.append(Upsample(ch))
                    res *= 2
                self.up.append(TimestepSequential(layers))
        self.out = nn.Sequential(GN(ch), nn.SiLU(), zero_module(nn.Conv2d(ch, cfg["in_ch"], 3, padding=1)))

    def _run(self, blk, h, emb, ctx, mask):
        if self.grad_checkpointing and self.training:
            return checkpoint(blk, h, emb, ctx, mask, use_reentrant=False)
        return blk(h, emb, ctx, mask)

    def forward(self, x, t, ctx, mask, pooled):
        emb = self.time_mlp(timestep_embedding(t, self.base).to(x.dtype)) + self.pool_mlp(pooled.to(x.dtype))
        h = self.conv_in(x)
        hs = [h]
        for blk in self.down:
            h = self._run(blk, h, emb, ctx, mask)
            hs.append(h)
        h = self._run(self.mid, h, emb, ctx, mask)
        for blk in self.up:
            h = self._run(blk, torch.cat([h, hs.pop()], dim=1), emb, ctx, mask)
        return self.out(h)


def load_unet(path, device, use_ema=True):
    from ..utils.ckpt import load_checkpoint
    ck = load_checkpoint(path)
    model = UNet(ck["unet_cfg"])
    use = (use_ema and ck.get("ema") is not None) or ck.get("model") is None
    sd = ck["ema"] if use else ck["model"]
    model.load_state_dict(sd)
    return model.to(device).eval(), ck
