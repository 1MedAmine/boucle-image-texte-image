"""Évaluation du générateur texte -> image sur les descriptions du test (espèces jamais vues).

    python scripts/eval_generator.py --data_dir /kaggle/input/cub-data --ldm_ckpt /kaggle/input/ldm/ldm_ema.pt \
        --vae_ckpt /kaggle/input/vae/vae.pt --clip_ckpt /kaggle/input/clip-main/best.pt \
        --judge_ckpt /kaggle/input/clip-judge/best.pt --guidance 1,2,3,4,5,7 --num_images 5000 \
        --out_dir /kaggle/working/eval_generator

FID (Inception-v3, vs les vraies images du test), CLIP-score et R-precision (CLIP juge) pour chaque valeur
de guidance w : de quoi tracer la courbe qualité / fidélité au texte. Pour le chiffre final comparable à la
littérature : --num_images 0 (une image par description du test, ~29 000) avec le meilleur w.
"""

import argparse
import csv
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore  # noqa: E402
from cubloop.metrics.generation import clip_score, make_fid, r_precision  # noqa: E402
from cubloop.pipeline import LoopPipeline  # noqa: E402
from cubloop.utils.misc import save_json  # noqa: E402
from cubloop.viz import save_grid_with_captions  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ldm_ckpt", required=True)
    ap.add_argument("--vae_ckpt", required=True)
    ap.add_argument("--clip_ckpt", required=True)
    ap.add_argument("--judge_ckpt", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--guidance", default="1,2,3,4,5,7")
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--sampler", default="dpmpp2m", choices=["dpmpp2m", "ddim"])
    ap.add_argument("--num_images", type=int, default=5000, help="0 = toutes les descriptions du test")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_fid", action="store_true")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    store = CUBStore(args.data_dir)
    pipe = LoopPipeline(device, clip_ckpt=args.clip_ckpt, ldm_ckpt=args.ldm_ckpt, vae_ckpt=args.vae_ckpt,
                        judge_ckpt=args.judge_ckpt, amp=not args.no_amp, vocab_fingerprint=store.vocab.fingerprint())
    test_idx = [int(i) for i in store.indices("test") if store.captions[int(i)]]
    pairs = [(i, c) for i in test_idx for c in range(len(store.captions[i]))]
    rng = np.random.RandomState(args.seed)
    rng.shuffle(pairs)
    if args.num_images:
        pairs = pairs[: args.num_images]
    print(f"{len(pairs)} descriptions du test à générer par valeur de guidance")

    fid = None if args.no_fid else make_fid(device)
    if fid is not None:
        for s in range(0, len(test_idx), 64):
            real = torch.stack([store.image_tensor(i) for i in test_idx[s:s + 64]]).to(device)
            fid.update(real, real=True)

    rows = []
    for w in [float(x) for x in args.guidance.split(",")]:
        t0 = time.time()
        if fid is not None:
            fid.reset()
        img_embs, txt_embs, owners, examples = [], [], [], []
        for s in range(0, len(pairs), args.batch_size):
            chunk = pairs[s:s + args.batch_size]
            tokens = torch.stack([store.encode_caption(store.captions[i][c]) for i, c in chunk])
            imgs, _, _ = pipe.generate(tokens, n=1, guidance=w, steps=args.steps, sampler=args.sampler,
                                       seed=args.seed + s, rerank=False)
            if fid is not None:
                fid.update(imgs, real=False)
            if pipe.judge is not None:
                img_embs.append(pipe.judge_image(imgs).float())
                txt_embs.append(pipe.judge_text(tokens).float())
            owners += [i for i, _ in chunk]
            if len(examples) < 16:
                examples += [(imgs[k].cpu(), " ".join(store.captions[i][c])) for k, (i, c) in enumerate(chunk)][:16 - len(examples)]
            if (s // args.batch_size) % 20 == 0:
                print(f"  w={w} : {min(s + args.batch_size, len(pairs))}/{len(pairs)} ({time.time() - t0:.0f} s)", flush=True)
        row = {"guidance": w, "n_images": len(pairs), "steps": args.steps, "sampler": args.sampler}
        if fid is not None:
            row["FID"] = round(float(fid.compute().item()), 3)
        if img_embs:
            I, T = torch.cat(img_embs), torch.cat(txt_embs)
            row["CLIP_score_judge"] = round(clip_score(I, T), 3)
            row["R_precision_judge"] = round(r_precision(I, T, owners, seed=args.seed), 3)
        row["seconds"] = round(time.time() - t0, 1)
        rows.append(row)
        print(row, flush=True)
        save_grid_with_captions([e[0] for e in examples], [e[1] for e in examples],
                                os.path.join(args.out_dir, f"examples_w{w:g}.png"))
        save_json(rows, os.path.join(args.out_dir, "metrics.json"))
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w_.writeheader()
        w_.writerows(rows)
    print(f"résultats -> {args.out_dir}/metrics.csv")


if __name__ == "__main__":
    main()
