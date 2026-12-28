"""Évaluation des captioners sur le test (50 espèces jamais vues).

    python scripts/eval_captioner.py --data_dir /kaggle/input/cub-data \
        --ckpts lstm=/kaggle/input/cap-lstm/best.pt,xe=/kaggle/input/cap-tf/best.pt,scst=/kaggle/input/cap-scst/best.pt \
        --clip_ckpt /kaggle/input/clip-main/best.pt --out_dir /kaggle/working/eval_captioner

Pour chaque modèle : glouton, beam search, beam search + rerank CLIP-CUB. BLEU-1..4, ROUGE-L, CIDEr-D
(+ METEOR et SPICE si Java est installé, avec --coco_extra).
"""

import argparse
import csv
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore  # noqa: E402
from cubloop.metrics.captioning import caption_metrics, try_coco_metrics  # noqa: E402
from cubloop.pipeline import LoopPipeline  # noqa: E402
from cubloop.utils.misc import save_json  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--ckpts", required=True, help="nom=chemin,nom=chemin,...")
    ap.add_argument("--clip_ckpt", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--length_penalty", type=float, default=0.6)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_images", type=int, default=0)
    ap.add_argument("--coco_extra", action="store_true", help="METEOR et SPICE (Java requis)")
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    store = CUBStore(args.data_dir)
    idx = [int(i) for i in store.indices(args.split) if store.captions[int(i)]]
    if args.max_images:
        idx = idx[: args.max_images]
    refs = [store.captions[i] for i in idx]
    table = []
    for item in args.ckpts.split(","):
        name, path = item.split("=", 1)
        pipe = LoopPipeline(device, captioner_ckpt=path, clip_ckpt=args.clip_ckpt, amp=not args.no_amp,
                            vocab_fingerprint=store.vocab.fingerprint())
        variants = {"greedy": [], f"beam{args.beam}": [], f"beam{args.beam}+rerank": []}
        for s in range(0, len(idx), args.batch_size):
            chunk = idx[s:s + args.batch_size]
            images = torch.stack([store.image_tensor(i) for i in chunk])
            g, _, _ = pipe.describe(images, beam=1, max_len=store.max_len)
            variants["greedy"] += [store.vocab.decode(x) for x in g.tolist()]
            best, beams, sims = pipe.describe(images, beam=args.beam, rerank=pipe.clip is not None,
                                              length_penalty=args.length_penalty, max_len=store.max_len)
            variants[f"beam{args.beam}"] += [store.vocab.decode(x) for x in beams[:, 0].tolist()]
            if pipe.clip is not None:
                variants[f"beam{args.beam}+rerank"] += [store.vocab.decode(x) for x in best.tolist()]
            print(f"  {name} : {min(s + args.batch_size, len(idx))}/{len(idx)}", flush=True)
        for vname, hyps in variants.items():
            if not hyps:
                continue
            m = caption_metrics(hyps, refs)
            if args.coco_extra:
                m.update(try_coco_metrics(hyps, refs))
            row = {"model": name, "decoding": vname, **{k: round(v * (100 if "BLEU" in k or "ROUGE" in k else 1), 4)
                                                       if isinstance(v, float) else v for k, v in m.items()}}
            table.append(row)
            print(row)
            with open(os.path.join(args.out_dir, f"pred_{name}_{vname}.json"), "w", encoding="utf-8") as f:
                json.dump([{"key": store.records[i]["key"], "pred": " ".join(h), "refs": [" ".join(r) for r in rr]}
                           for i, h, rr in zip(idx, hyps, refs)], f, indent=1, ensure_ascii=False)
        del pipe
    save_json(table, os.path.join(args.out_dir, "metrics.json"))
    keys = sorted({k for r in table for k in r}, key=lambda k: (k not in ("model", "decoding"), k))
    with open(os.path.join(args.out_dir, "metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(table)
    print(f"résultats -> {args.out_dir}/metrics.csv (BLEU et ROUGE-L en %, CIDEr-D brut)")


if __name__ == "__main__":
    main()
