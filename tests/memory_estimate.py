"""Estimation de la mémoire GPU de chaque entraînement, sans GPU.

On mesure, en demi-précision simulée sur CPU, la taille des activations gardées pour la rétropropagation sur un
petit batch, puis on extrapole linéairement au batch réel. On ajoute poids, gradients et états d'Adam (fp32).
C'est une estimation : le cache de l'allocateur CUDA et les espaces de travail cuDNN ajoutent ~1 à 2 Go.

    python tests/memory_estimate.py
"""

import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.models.captioner import build_captioner, default_captioner_config  # noqa: E402
from cubloop.models.clip_cub import CLIPCUB, clip_loss, default_clip_config  # noqa: E402
from cubloop.models.evaluators import AttributeClassifier  # noqa: E402
from cubloop.models.unet import UNet  # noqa: E402
from cubloop.models.vae import AutoencoderKL, NLayerDiscriminator, kl_loss  # noqa: E402

GB = 1024 ** 3
V, L = 5400, 32   # taille de vocabulaire réaliste pour CUB


def saved_bytes(fn):
    seen, total = set(), [0]

    def pack(t):
        key = (t.untyped_storage().data_ptr(), t.dtype)
        if key not in seen:
            seen.add(key)
            total[0] += t.untyped_storage().nbytes()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        with torch.autocast("cpu", dtype=torch.float16):
            loss = fn()
    loss.float().backward()
    return total[0]


def state_bytes(*models, adam=True):
    n_train = sum(p.numel() for m in models for p in m.parameters() if p.requires_grad)
    n_all = sum(p.numel() for m in models for p in m.parameters())
    return n_all * 4 + n_train * 4 * (3 if adam else 1)   # poids + gradient + 2 moments d'Adam


def report(name, act_small, small_bs, real_bs, states, extra=0.0):
    act = act_small / small_bs * real_bs
    total = (act + states) / GB + extra
    flag = "OK" if total < 13.5 else ("JUSTE" if total < 15 else "TROP")
    print(f"{name:52s} activations {act / GB:5.2f} Go + états {states / GB:4.2f} Go + extra {extra:3.1f} "
          f"= {total:5.2f} Go / 15 Go  [{flag}]", flush=True)


def tok(b):
    t = torch.randint(4, V, (b, L))
    t[:, 0] = 1
    t[:, -6:] = 0
    t[:, -7] = 2
    return t


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="clip,captioner,scst,attr,vae,unet")
    only = set(ap.parse_args().only.split(","))
    torch.manual_seed(0)
    # CLIP-CUB
    for variant, bs in ((("main", 128), ("judge", 128)) if "clip" in only else ()):
        m = CLIPCUB(V, L, default_clip_config(variant), pretrained=False).train()
        b = 8
        x = torch.randint(0, 255, (b, 3, 256, 256), dtype=torch.uint8)
        act = saved_bytes(lambda: clip_loss(*m(x, tok(b)), torch.arange(b), 0.3))
        report(f"CLIP {variant} (batch {bs}, 256 px)", act, b, bs, state_bytes(m))
    # captioners
    for arch in (("transformer", "lstm") if "captioner" in only else ()):
        m = build_captioner(V, L, default_captioner_config(arch), pretrained=False).train()
        b = 4
        x = torch.randint(0, 255, (b, 3, 256, 256), dtype=torch.uint8)
        t = tok(b)

        def f():
            out = m(x, t[:, :-1])
            return F.cross_entropy(out["logits"].float().reshape(-1, V), t[:, 1:].reshape(-1), ignore_index=0)

        report(f"captioner {arch} (batch 64, 256 px)", saved_bytes(f), b, 64, state_bytes(m))
    # SCST : CNN gelé, 32 images x 5 descriptions
    if "scst" in only:
        scst_estimate()
    if "attr" in only:
        attr_estimate()
    if "vae" in only:
        vae_estimate()
    if "unet" in only:
        unet_estimate()


def scst_estimate():
    m = build_captioner(V, L, default_captioner_config("transformer"), pretrained=False).eval()
    for p in m.cnn_parameters():
        p.requires_grad_(False)
    b, n = 4, 5
    x = torch.randint(0, 255, (b, 3, 256, 256), dtype=torch.uint8)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        feats = m.cnn_features(x)
    t = tok(b * n)

    def f():
        enc = m.expand_enc(m.encode(x, cnn_feats=feats), n)
        logits = m.forward_from_enc(enc, t[:, :-1])
        return F.log_softmax(logits.float(), -1).gather(-1, t[:, 1:].unsqueeze(-1)).mean()

    report("SCST (32 images x 5 échantillons)", saved_bytes(f), b, 32, state_bytes(m))


def attr_estimate():
    m = AttributeClassifier("resnet50", pretrained=False).train()
    b = 8
    x = torch.randint(0, 255, (b, 3, 256, 256), dtype=torch.uint8)
    report("classifieur d'attributs (batch 64)", saved_bytes(lambda: m(x).float().mean()), b, 64, state_bytes(m))


def vae_estimate():
    try:
        import lpips
        lp = lpips.LPIPS(net="vgg", pretrained=True, pnet_rand=True, verbose=False).eval()
        for p in lp.parameters():
            p.requires_grad_(False)
    except Exception:  # noqa: BLE001
        lp = None
    vae, disc = AutoencoderKL({"ch": 64}).train(), NLayerDiscriminator().train()
    for res, bs in ((128, 16), (256, 8)):
        b = 1
        x = torch.rand(b, 3, res, res) * 2 - 1

        def f():
            rec, mu, lv = vae(x)
            loss = (x - rec).abs().mean() + 1e-6 * kl_loss(mu, lv) - 0.5 * disc(rec).mean()
            if lp is not None:
                loss = loss + lp(x, rec).mean()
            return loss

        act = saved_bytes(f)
        report(f"VAE ch 64 + LPIPS + PatchGAN ({res} px, batch {bs})", act, b, bs, state_bytes(vae, disc))


def unet_estimate():
    for base, bs in ((128, 32), (160, 32)):
        u = UNet({"base": base}).train()
        b = 4
        zt = torch.randn(b, 4, 32, 32)
        ctx, mask = torch.randn(b, L, 512), torch.ones(b, L, dtype=torch.bool)
        act = saved_bytes(lambda: (u(zt, torch.randint(0, 1000, (b,)), ctx, mask, torch.randn(b, 512)).float() ** 2).mean())
        ema = sum(p.numel() for p in u.parameters()) * 4 / GB
        report(f"U-Net base {base} (batch {bs} par GPU, + EMA, CLIP, VAE)", act, b, bs, state_bytes(u),
               extra=ema + 0.2 + 0.1)


if __name__ == "__main__":
    main()
