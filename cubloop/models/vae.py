"""VAE à régularisation KL (comme celui de Stable Diffusion, en plus petit).

256 x 256 x 3  ->  latent 32 x 32 x 4 (facteur 8). Le décodeur repasse du latent aux pixels.
Perte (voir scripts/train_vae.py) : L1 + LPIPS + beta x KL + discriminateur PatchGAN (hinge, poids adaptatif).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def default_vae_config():
    return {"ch": 64, "ch_mult": (1, 2, 4, 4), "num_res_blocks": 2, "z_channels": 4, "dropout": 0.0}


def Normalize(c):
    return nn.GroupNorm(32, c, eps=1e-6, affine=True)


class ResnetBlock(nn.Module):
    def __init__(self, cin, cout, dropout=0.0):
        super().__init__()
        self.norm1 = Normalize(cin)
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.norm2 = Normalize(cout)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(self.drop(F.silu(self.norm2(h))))
        return self.skip(x) + h


class AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = Normalize(c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(B, 3, C, H * W).permute(1, 0, 3, 2).unbind(0)  # (B, HW, C)
        h = F.scaled_dot_product_attention(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1)).squeeze(1)
        return x + self.proj(h.transpose(1, 2).reshape(B, C, H, W))


class Downsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, stride=2, padding=0)

    def forward(self, x):
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class Upsample(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return self.conv(F.interpolate(x, scale_factor=2.0, mode="nearest"))


class Encoder(nn.Module):
    def __init__(self, ch, ch_mult, num_res_blocks, z_channels, dropout, in_ch=3):
        super().__init__()
        self.conv_in = nn.Conv2d(in_ch, ch, 3, padding=1)
        blocks = []
        cin = ch
        for i, m in enumerate(ch_mult):
            cout = ch * m
            for _ in range(num_res_blocks):
                blocks.append(ResnetBlock(cin, cout, dropout))
                cin = cout
            if i != len(ch_mult) - 1:
                blocks.append(Downsample(cin))
        self.down = nn.Sequential(*blocks)
        self.mid = nn.Sequential(ResnetBlock(cin, cin, dropout), AttnBlock(cin), ResnetBlock(cin, cin, dropout))
        self.norm_out = Normalize(cin)
        self.conv_out = nn.Conv2d(cin, 2 * z_channels, 3, padding=1)

    def forward(self, x):
        h = self.mid(self.down(self.conv_in(x)))
        return self.conv_out(F.silu(self.norm_out(h)))


class Decoder(nn.Module):
    def __init__(self, ch, ch_mult, num_res_blocks, z_channels, dropout, out_ch=3):
        super().__init__()
        cin = ch * ch_mult[-1]
        self.conv_in = nn.Conv2d(z_channels, cin, 3, padding=1)
        self.mid = nn.Sequential(ResnetBlock(cin, cin, dropout), AttnBlock(cin), ResnetBlock(cin, cin, dropout))
        blocks = []
        for i, m in reversed(list(enumerate(ch_mult))):
            cout = ch * m
            for _ in range(num_res_blocks + 1):
                blocks.append(ResnetBlock(cin, cout, dropout))
                cin = cout
            if i != 0:
                blocks.append(Upsample(cin))
        self.up = nn.Sequential(*blocks)
        self.norm_out = Normalize(cin)
        self.conv_out = nn.Conv2d(cin, out_ch, 3, padding=1)

    def forward(self, z):
        h = self.up(self.mid(self.conv_in(z)))
        return self.conv_out(F.silu(self.norm_out(h)))


class AutoencoderKL(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        cfg = dict(default_vae_config(), **(cfg or {}))
        self.cfg = cfg
        z = cfg["z_channels"]
        self.encoder = Encoder(cfg["ch"], cfg["ch_mult"], cfg["num_res_blocks"], z, cfg["dropout"])
        self.decoder = Decoder(cfg["ch"], cfg["ch_mult"], cfg["num_res_blocks"], z, cfg["dropout"])
        self.quant_conv = nn.Conv2d(2 * z, 2 * z, 1)
        self.post_quant_conv = nn.Conv2d(z, z, 1)
        self.downsample_factor = 2 ** (len(cfg["ch_mult"]) - 1)

    def encode(self, x):
        """x dans [-1, 1] -> (moyenne, log-variance) du latent."""
        mean, logvar = self.quant_conv(self.encoder(x)).chunk(2, dim=1)
        return mean, logvar.clamp(-30.0, 20.0)

    def decode(self, z):
        return self.decoder(self.post_quant_conv(z))

    def forward(self, x, sample=True):
        mean, logvar = self.encode(x)
        z = mean + torch.exp(0.5 * logvar) * torch.randn_like(mean) if sample else mean
        return self.decode(z), mean, logvar

    def last_layer(self):
        return self.decoder.conv_out.weight


def kl_loss(mean, logvar):
    """KL(N(mu, sigma^2) || N(0, I)) : somme sur les dimensions du latent, moyenne sur le batch."""
    kl = 0.5 * (mean.float().pow(2) + logvar.float().exp() - 1.0 - logvar.float())
    return kl.flatten(1).sum(1).mean()


class NLayerDiscriminator(nn.Module):
    """Discriminateur PatchGAN (pix2pix / taming-transformers) : juge des patchs de l'image."""

    def __init__(self, in_ch=3, ndf=64, n_layers=3):
        super().__init__()
        layers = [nn.Conv2d(in_ch, ndf, 4, 2, 1), nn.LeakyReLU(0.2, True)]
        mult = 1
        for n in range(1, n_layers):
            prev, mult = mult, min(2 ** n, 8)
            layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 2, 1, bias=False), nn.BatchNorm2d(ndf * mult),
                       nn.LeakyReLU(0.2, True)]
        prev, mult = mult, min(2 ** n_layers, 8)
        layers += [nn.Conv2d(ndf * prev, ndf * mult, 4, 1, 1, bias=False), nn.BatchNorm2d(ndf * mult),
                   nn.LeakyReLU(0.2, True), nn.Conv2d(ndf * mult, 1, 4, 1, 1)]
        self.main = nn.Sequential(*layers)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.normal_(m.weight, 1.0, 0.02)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.main(x)


def load_vae(path, device):
    from ..utils.ckpt import load_checkpoint
    ck = load_checkpoint(path)
    vae = AutoencoderKL(ck["cfg"])
    vae.load_state_dict(ck["model"])
    vae.scale_factor = float(ck.get("scale_factor", 1.0))
    return vae.to(device).eval()
