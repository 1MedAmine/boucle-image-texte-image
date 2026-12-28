"""La boucle complète : image -> description -> image, avec les métriques de boucle et les figures.

Sur le test (espèces jamais vues) :
    python scripts/run_loop.py --data_dir /kaggle/input/cub-data --captioner_ckpt .../cap_scst/best.pt \
        --clip_ckpt .../clip_main/best.pt --ldm_ckpt .../ldm/ldm_ema.pt --vae_ckpt .../vae/vae.pt \
        --judge_ckpt .../clip_judge/best.pt --attr_ckpt .../attr_clf/best.pt --out_dir /kaggle/working/loop

Sur vos propres images : ajouter --images_dir dossier/ (recadrage carré central).

Mesures (avec des modèles juges qui n'ont servi ni à l'entraînement ni au rerank) :
- similarité image d'entrée / image régénérée (CLIP juge)
- rang de l'image source quand on cherche, parmi toutes les images du test, celle qui ressemble le plus à
  l'image régénérée (R@1, R@5, R@10, rang médian), et espèce du plus proche voisin
- accord des 312 attributs prédits (et des attributs de couleur) entre entrée et sortie
- tout cela pour la description prédite ET pour une description humaine : l'écart mesure ce que perd le captioner
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.cub import load_custom_image  # noqa: E402
from cubloop.data.datasets import CUBStore  # noqa: E402
from cubloop.metrics.captioning import CiderD  # noqa: E402
from cubloop.models.decoding import to_clip_tokens  # noqa: E402
from cubloop.pipeline import LoopPipeline  # noqa: E402
from cubloop.utils.misc import save_json  # noqa: E402
from cubloop.viz import save_loop_figure  # noqa: E402

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, help="cache de données (vocabulaire, images du test)")
    ap.add_argument("--captioner_ckpt", required=True)
    ap.add_argument("--clip_ckpt", required=True)
    ap.add_argument("--ldm_ckpt", required=True)
    ap.add_argument("--vae_ckpt", required=True)
    ap.add_argument("--judge_ckpt", default=None)
    ap.add_argument("--attr_ckpt", default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--images_dir", default=None, help="images externes (sinon : le split du cache)")
    ap.add_argument("--center_crop", action="store_true",
                    help="avec --images_dir : ne pas chercher les images dans CUB, recadrage carré central")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_images", type=int, default=500, help="0 = tout le split")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--no_caption_rerank", action="store_true")
    ap.add_argument("--n_gen", type=int, default=4, help="images générées par description (rerank)")
    ap.add_argument("--no_image_rerank", action="store_true")
    ap.add_argument("--guidance", type=float, default=4.0)
    ap.add_argument("--steps", type=int, default=25)
    ap.add_argument("--sampler", default="dpmpp2m", choices=["dpmpp2m", "ddim"])
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--figure_rows", type=int, default=10)
    ap.add_argument("--save_images", type=int, default=64)
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(os.path.join(args.out_dir, "images"), exist_ok=True)
    store = CUBStore(args.data_dir)
    vocab, max_len = store.vocab, store.max_len
    pipe = LoopPipeline(device, captioner_ckpt=args.captioner_ckpt, clip_ckpt=args.clip_ckpt, ldm_ckpt=args.ldm_ckpt,
                        vae_ckpt=args.vae_ckpt, judge_ckpt=args.judge_ckpt, attr_ckpt=args.attr_ckpt,
                        amp=not args.no_amp, vocab_fingerprint=vocab.fingerprint())

    # ------------------------------------------------------------ entrées
    if args.images_dir:
        files = sorted(f for f in os.listdir(args.images_dir) if f.lower().endswith(IMG_EXT))
        stem_to_idx = {os.path.basename(r["key"]): i for i, r in enumerate(store.records)}
        matched = [stem_to_idx.get(os.path.splitext(f)[0]) for f in files]
        if files and all(m is not None for m in matched) and not args.center_crop:
            # images de CUB avec leur nom d'origine : on reprend le recadrage par boîte et les descriptions humaines
            print("images reconnues comme des images CUB : recadrage par boîte englobante + descriptions humaines")
            idx = matched
            names = [store.records[i]["key"] for i in idx]
            inputs = None
            has_gt = True
        else:
            names = files
            inputs = [torch.from_numpy(load_custom_image(os.path.join(args.images_dir, f))).permute(2, 0, 1)
                      for f in files]
            idx = [None] * len(files)
            has_gt = False
    else:
        idx = [int(i) for i in store.indices(args.split) if store.captions[int(i)]]
        if args.max_images:
            rng = np.random.RandomState(args.seed)
            idx = sorted(rng.choice(idx, size=min(args.max_images, len(idx)), replace=False).tolist())
        names = [store.records[i]["key"] for i in idx]
        inputs = None
        has_gt = True

    def get_images(k0, k1):
        if inputs is not None:
            return torch.stack(inputs[k0:k1])
        return torch.stack([store.image_tensor(i) for i in idx[k0:k1]])

    # galerie pour la recherche de l'image source (toutes les images du split, embeddings du juge)
    gallery, gallery_idx = None, None
    if pipe.judge is not None and has_gt:
        gallery_idx = sorted({int(i) for i in store.indices(args.split)} | {int(i) for i in idx})
        embs = []
        for s in range(0, len(gallery_idx), 64):
            embs.append(pipe.judge_image(torch.stack([store.image_tensor(i) for i in gallery_idx[s:s + 64]])).float())
        gallery = torch.cat(embs)
        pos_in_gallery = {g: k for k, g in enumerate(gallery_idx)}
        gallery_cls = torch.tensor([int(store.class_ids[i]) for i in gallery_idx], device=device)

    thresholds = None
    color_mask = None
    if pipe.attr is not None:
        t = getattr(pipe.attr, "thresholds", None)
        thresholds = torch.tensor(t if t is not None else [0.5] * 312, device=device).float()
        names_attr = store.attr_names or []
        color_mask = torch.tensor(["color" in n for n in names_attr] if names_attr else [True] * 312, device=device)

    cider = CiderD([store.captions[i] for i in idx]) if has_gt else None
    rows, fig_rows, saved = [], [], 0
    for s in range(0, len(names), args.batch_size):
        images = get_images(s, s + args.batch_size).to(device)
        B = images.size(0)
        best, beams, csims = pipe.describe(images, beam=args.beam, rerank=not args.no_caption_rerank, max_len=max_len)
        pred_tokens = to_clip_tokens(best, max_len)
        gen_pred, _, _ = pipe.generate(pred_tokens, n=args.n_gen, guidance=args.guidance, steps=args.steps,
                                       sampler=args.sampler, seed=args.seed + s, rerank=not args.no_image_rerank)
        gen_gt = None
        if has_gt:
            gt_tokens = torch.stack([store.encode_caption(store.captions[i][0]) for i in idx[s:s + B]]).to(device)
            gen_gt, _, _ = pipe.generate(gt_tokens, n=args.n_gen, guidance=args.guidance, steps=args.steps,
                                         sampler=args.sampler, seed=args.seed + s, rerank=not args.no_image_rerank)
        res = [{"name": names[s + k], "pred_caption": vocab.decode_str(best[k])} for k in range(B)]
        if has_gt:
            for k in range(B):
                i = idx[s + k]
                res[k]["gt_caption"] = " ".join(store.captions[i][0])
                res[k]["species"] = store.records[i]["class_name"]
                res[k]["caption_CIDEr-D"] = cider.score(vocab.decode(best[k]), cider.prepare_refs(store.captions[i]))
        if pipe.judge is not None:
            e_in = pipe.judge_image(images).float()
            variants = [("pred", gen_pred)] + ([("gt", gen_gt)] if gen_gt is not None else [])
            e_txt = pipe.judge_text(pred_tokens).float()
            for k in range(B):
                res[k]["judge_caption_image_sim"] = float((e_txt[k] * e_in[k]).sum())
            for tag, gen in variants:
                e_gen = pipe.judge_image(gen).float()
                sim = (e_in * e_gen).sum(-1)
                for k in range(B):
                    res[k][f"sim_input_{tag}"] = float(sim[k])
                if gallery is not None:
                    scores = e_gen @ gallery.t()
                    for k in range(B):
                        src = pos_in_gallery[idx[s + k]]
                        rank = int((scores[k] > scores[k, src]).sum().item()) + 1
                        res[k][f"rank_source_{tag}"] = rank
                        sc = scores[k].clone()
                        sc[src] = -1e9
                        res[k][f"nn_same_species_{tag}"] = int(gallery_cls[int(sc.argmax())] == gallery_cls[src])
        if pipe.attr is not None:
            p_in = pipe.attributes(images)
            b_in = p_in >= thresholds
            for tag, gen in [("pred", gen_pred)] + ([("gt", gen_gt)] if gen_gt is not None else []):
                b_gen = pipe.attributes(gen) >= thresholds
                agree = (b_in == b_gen).float()
                for k in range(B):
                    res[k][f"attr_agree_{tag}"] = float(agree[k].mean())
                    res[k][f"color_attr_agree_{tag}"] = float(agree[k][color_mask].mean())
        rows += res
        for k in range(B):
            if len(fig_rows) < args.figure_rows:
                fig_rows.append({"input": images[k].cpu(), "pred_caption": res[k]["pred_caption"],
                                 "gen_pred": gen_pred[k].cpu(),
                                 "gt_caption": res[k].get("gt_caption"),
                                 "gen_gt": gen_gt[k].cpu() if gen_gt is not None else None})
            if saved < args.save_images:
                from PIL import Image
                base = f"{saved:03d}"
                Image.fromarray(images[k].permute(1, 2, 0).cpu().numpy()).save(os.path.join(args.out_dir, "images", f"{base}_input.png"))
                Image.fromarray(gen_pred[k].permute(1, 2, 0).cpu().numpy()).save(os.path.join(args.out_dir, "images", f"{base}_gen_pred.png"))
                if gen_gt is not None:
                    Image.fromarray(gen_gt[k].permute(1, 2, 0).cpu().numpy()).save(os.path.join(args.out_dir, "images", f"{base}_gen_gt.png"))
                saved += 1
        print(f"  {min(s + B, len(names))}/{len(names)} | {res[0]['pred_caption']}", flush=True)

    save_loop_figure(fig_rows, os.path.join(args.out_dir, "loop_examples.png"),
                     title=f"Boucle image -> texte -> image (guidance {args.guidance:g}, {args.n_gen} essais + rerank)")
    with open(os.path.join(args.out_dir, "per_image.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    summary = {"n_images": len(rows), "guidance": args.guidance, "n_gen": args.n_gen, "beam": args.beam,
               "caption_rerank": not args.no_caption_rerank, "image_rerank": not args.no_image_rerank}
    for key in sorted({k for r in rows for k in r}):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        if not vals:
            continue
        if key.startswith("rank_source"):
            v = np.array(vals)
            tag = key.split("_")[-1]
            summary[f"source_R@1_{tag}"] = float((v <= 1).mean() * 100)
            summary[f"source_R@5_{tag}"] = float((v <= 5).mean() * 100)
            summary[f"source_R@10_{tag}"] = float((v <= 10).mean() * 100)
            summary[f"source_median_rank_{tag}"] = float(np.median(v))
            summary["gallery_size"] = len(gallery_idx) if gallery_idx else None
        else:
            summary[key] = float(np.mean(vals))
    save_json(summary, os.path.join(args.out_dir, "summary.json"))
    print("résumé :", summary)


if __name__ == "__main__":
    main()
