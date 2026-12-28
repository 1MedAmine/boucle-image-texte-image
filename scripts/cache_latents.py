"""Étape 1c : encode toutes les images avec le VAE (original + miroir) pour accélérer la diffusion.

    python scripts/cache_latents.py --data_dir /kaggle/input/cub-data --vae_ckpt /kaggle/input/vae/vae.pt \
        --out /kaggle/working/latents/latents.pt

On garde la moyenne et la log-variance du latent (fp16) : pendant l'entraînement de la diffusion, on tire
z = moyenne + écart-type x bruit, comme Stable Diffusion.
"""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore  # noqa: E402
from cubloop.models.common import u8_to_pm1  # noqa: E402
from cubloop.models.vae import load_vae  # noqa: E402
from cubloop.utils.misc import autocast_ctx  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--vae_ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    store = CUBStore(args.data_dir)
    vae = load_vae(args.vae_ckpt, device)
    idx = sorted(int(i) for s in args.splits.split(",") for i in store.indices(s))
    means, logvars = [], []
    with torch.no_grad():
        for s in range(0, len(idx), args.batch_size):
            x = torch.stack([store.image_tensor(i) for i in idx[s:s + args.batch_size]]).to(device)
            x = u8_to_pm1(x)
            pair_m, pair_l = [], []
            for flip in (False, True):
                xi = x.flip(-1) if flip else x
                with autocast_ctx(device, not args.no_amp):
                    m, lv = vae.encode(xi)
                pair_m.append(m.float().half().cpu())
                pair_l.append(lv.float().half().cpu())
            means.append(torch.stack(pair_m, 1))
            logvars.append(torch.stack(pair_l, 1))
            if (s // args.batch_size) % 50 == 0:
                print(f"  {min(s + args.batch_size, len(idx))}/{len(idx)}", flush=True)
    out = {"indices": torch.tensor(idx), "mean": torch.cat(means), "logvar": torch.cat(logvars),
           "scale_factor": vae.scale_factor, "vae_cfg": vae.cfg, "vocab_fingerprint": store.vocab.fingerprint()}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save(out, args.out)
    print(f"latents {tuple(out['mean'].shape)} -> {args.out} (facteur d'échelle {vae.scale_factor:.5f})")


if __name__ == "__main__":
    main()
