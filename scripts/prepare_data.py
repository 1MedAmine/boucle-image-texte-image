"""Étape 0 : construit le cache de données (CPU suffit, 2 à 5 minutes).

Exemple (Kaggle) :
    python scripts/prepare_data.py --input_root /kaggle/input --out_dir /kaggle/working/cub_data

Sortie : images_256.npy (recadrées autour de l'oiseau), meta.pkl (descriptions, split, attributs,
vocabulaire), summary.json. Ce dossier sert ensuite d'input à toutes les autres étapes.
"""

import argparse
import os
import pickle
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.cub import (assign_split, discover, load_and_crop, load_attribute_names,  # noqa: E402
                              load_captions, load_records)
from cubloop.data.vocab import Vocab  # noqa: E402
from cubloop.utils.misc import save_json  # noqa: E402

_SIZE = 256


def _work(args):
    path, bbox = args
    return load_and_crop(path, bbox, _SIZE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_root", default="/kaggle/input")
    ap.add_argument("--out_dir", default="/kaggle/working/cub_data")
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--max_len", type=int, default=32, help="longueur max d'une description, <bos> et <eos> compris")
    ap.add_argument("--min_freq", type=int, default=3)
    ap.add_argument("--val_fraction", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="debug : ne garder que N images")
    args = ap.parse_args()

    global _SIZE
    _SIZE = args.size
    t0 = time.time()
    paths = discover(args.input_root)
    print("Fichiers trouvés :")
    for k, v in paths.items():
        print(f"  {k:28s} {v}")

    records = load_records(paths)
    records = load_captions(paths, records)
    split_source = assign_split(paths, records, seed=args.seed, val_fraction=args.val_fraction)
    records = [r for r in records if r.get("split") and r.get("captions")]
    if args.limit:
        records = records[: args.limit]
    print(f"{len(records)} images gardées, split = {split_source}")

    train_tokens = [c for r in records if r["split"] == "train" for c in r["captions"]]
    vocab = Vocab.build(train_tokens, min_freq=args.min_freq)
    lengths = [len(c) for r in records for c in r["captions"]]
    print(f"vocabulaire : {len(vocab)} mots | longueur des descriptions : moyenne {np.mean(lengths):.1f}, "
          f"max {max(lengths)}, > {args.max_len - 2} mots : {np.mean(np.array(lengths) > args.max_len - 2) * 100:.2f} %")

    os.makedirs(args.out_dir, exist_ok=True)
    img_path = os.path.join(args.out_dir, "images_256.npy")
    arr = np.lib.format.open_memmap(img_path, mode="w+", dtype=np.uint8, shape=(len(records), args.size, args.size, 3))
    jobs = [(r["path"], r["bbox"]) for r in records]
    with Pool(max(1, args.workers)) as pool:
        for i, img in enumerate(pool.imap(_work, jobs, chunksize=32)):
            arr[i] = img
            if (i + 1) % 1000 == 0:
                print(f"  {i + 1}/{len(records)} images recadrées ({time.time() - t0:.0f} s)")
    arr.flush()
    del arr

    for r in records:
        r.pop("path", None)
    class_names = {}
    for r in records:
        class_names[r["class_id"]] = r["class_name"]
    meta = {
        "records": records,
        "vocab_itos": vocab.itos,
        "max_len": args.max_len,
        "attr_names": load_attribute_names(paths),
        "class_names": class_names,
        "split_source": split_source,
        "image_size": args.size,
    }
    with open(os.path.join(args.out_dir, "meta.pkl"), "wb") as f:
        pickle.dump(meta, f)

    counts = Counter(r["split"] for r in records)
    summary = {
        "n_images": len(records),
        "splits": dict(counts),
        "n_classes": {s: len({r["class_id"] for r in records if r["split"] == s}) for s in counts},
        "split_source": split_source,
        "vocab_size": len(vocab),
        "vocab_fingerprint": vocab.fingerprint(),
        "captions_per_image_mean": float(np.mean([len(r["captions"]) for r in records])),
        "has_attributes": "attrs" in records[0],
        "seconds": round(time.time() - t0, 1),
    }
    save_json(summary, os.path.join(args.out_dir, "summary.json"))
    print(summary)


if __name__ == "__main__":
    main()
