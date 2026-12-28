"""Le générateur recopie-t-il ses images d'entraînement ?

La diffusion voit environ 1 100 fois chaque photo d'entraînement (150 000 steps x 64 images pour 8 412 photos) : il
faut vérifier qu'elle ne se contente pas de les restituer. Pour chaque image générée, on cherche la photo
d'entraînement la plus proche (miroir compris), de deux façons :
- pixels : corrélation entre les deux images réduites en 32 x 32, qui détecte les copies
- juge (facultatif) : similarité dans l'espace du CLIP juge, qui détecte les images de même contenu

La référence est la même recherche en partant de vraies photos du test, que le modèle n'a jamais vues. Des images
recopiées seraient nettement plus proches de l'entraînement que ces vraies photos.

    python scripts/verifie_memorisation.py --data_dir DATA --images_dir loop/images --out_dir memorisation \
        [--judge_ckpt clip_judge/best.pt]
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore  # noqa: E402
from cubloop.pipeline import LoopPipeline  # noqa: E402
from cubloop.utils.misc import save_json  # noqa: E402


def thumbnails(images, size=32):
    """Vignettes centrées et réduites (B, D) : le produit scalaire de deux vignettes est leur corrélation."""
    x = F.interpolate(images.float(), size=(size, size), mode="area").flatten(1)
    return F.normalize(x - x.mean(1, keepdim=True), dim=1)


def describe(pipe, get, n, batch_size, name, flip=False):
    """Vignettes et représentations du juge pour n images ; avec flip, celles de l'image et de son miroir."""
    thumbs, embs, t0 = [], [], time.time()
    for s in range(0, n, batch_size):
        x = torch.stack([get(k) for k in range(s, min(s + batch_size, n))])
        for v in ([x, x.flip(-1)] if flip else [x]):
            thumbs.append(thumbnails(v))
        if pipe is not None:
            embs.append(pipe.judge_image(x).float().cpu())
        if (s // batch_size) % 20 == 0:
            print(f"  {name} : {min(s + batch_size, n)}/{n} ({time.time() - t0:.0f} s)", flush=True)
    return thumbs, torch.cat(embs) if embs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--images_dir", required=True, help="images générées (sortie loop/images de run_loop.py)")
    ap.add_argument("--pattern", default="*_gen_*.png")
    ap.add_argument("--judge_ckpt", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--reference", type=int, default=500, help="vraies photos du test servant de référence")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--figure_rows", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    store = CUBStore(args.data_dir, in_memory=False)
    pipe = LoopPipeline(device, judge_ckpt=args.judge_ckpt, amp=not args.no_amp) if args.judge_ckpt else None

    files = sorted(glob.glob(os.path.join(args.images_dir, args.pattern)))
    if not files:
        raise FileNotFoundError(f"aucune image {args.pattern} dans {args.images_dir}")
    train = [int(i) for i in store.indices("train")]
    test = [int(i) for i in store.indices("test")]
    rng = np.random.RandomState(args.seed)
    test = sorted(rng.choice(test, size=min(args.reference, len(test)), replace=False).tolist())

    def load(k):
        img = Image.open(files[k]).convert("RGB")
        return torch.from_numpy(np.array(img)).permute(2, 0, 1)

    # l'entraînement augmente les photos par miroir : on compare aussi au miroir de chaque photo
    t_thumb, t_emb = describe(pipe, lambda k: store.image_tensor(train[k]), len(train), args.batch_size,
                              "entraînement", flip=True)
    plain, mirror = torch.cat(t_thumb[0::2]), torch.cat(t_thumb[1::2])

    def nearest(get, n, name):
        thumb, emb = describe(pipe, get, n, args.batch_size, name)
        thumb = torch.cat(thumb)
        pixel = torch.maximum(thumb @ plain.t(), thumb @ mirror.t()).max(1)
        return pixel, (emb @ t_emb.t()).max(1) if emb is not None else None

    gen_p, gen_j = nearest(load, len(files), "images générées")
    ref_p, ref_j = nearest(lambda k: store.image_tensor(test[k]), len(test), "photos du test")

    def summary(v):
        v = v.numpy()
        return {"mediane": float(np.median(v)), "q95": float(np.quantile(v, 0.95)), "max": float(v.max())}

    out = {"n_generees": len(files), "n_reference": len(test), "n_entrainement": len(train),
           "pixels": {"images_generees": summary(gen_p.values), "photos_du_test": summary(ref_p.values)}}
    if gen_j is not None:
        out["juge"] = {"images_generees": summary(gen_j.values), "photos_du_test": summary(ref_j.values)}
    for seuil in (0.9, 0.95):
        out["pixels"][f"part_au_dessus_de_{seuil}"] = {
            "images_generees": float((gen_p.values > seuil).float().mean()),
            "photos_du_test": float((ref_p.values > seuil).float().mean())}
    save_json(out, os.path.join(args.out_dir, "memorisation.json"))
    for k, v in out.items():
        print(k, ":", v)

    # figure : les images générées les plus proches d'une photo d'entraînement, à côté de cette photo
    order = gen_p.values.argsort(descending=True)[:args.figure_rows].tolist()
    size, gap = store.image_size, 8
    canvas = Image.new("RGB", (len(order) * (size + gap) - gap, 2 * size + gap), "white")
    for c, k in enumerate(order):
        j = int(gen_p.indices[k])
        photo = store.image_tensor(train[j])
        if float(thumbnails(load(k)[None])[0] @ mirror[j]) > float(thumbnails(load(k)[None])[0] @ plain[j]):
            photo = photo.flip(-1)
        for r, x in enumerate((load(k), photo)):
            tile = Image.fromarray(x.permute(1, 2, 0).numpy()).resize((size, size))
            canvas.paste(tile, (c * (size + gap), r * (size + gap)))
        print(f"  {os.path.basename(files[k])} : corrélation {float(gen_p.values[k]):.3f} "
              f"avec {store.records[train[j]]['key']}")
    canvas.save(os.path.join(args.out_dir, "plus_proches.png"))


if __name__ == "__main__":
    main()
