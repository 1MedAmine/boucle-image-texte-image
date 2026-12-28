"""Repères pour lire les mesures de la boucle : les mêmes juges, appliqués à de vraies photos du test.

Une similarité de 0,54 ou un accord de 85 % ne veulent rien dire seuls. Pour les 500 images d'entrée de
scripts/run_loop.py, ce script calcule, avec le même CLIP juge et le même classifieur d'attributs :
- deux photos au hasard, d'espèces différentes : le plancher
- deux photos de la même espèce : ce qu'on obtient quand l'espèce est la bonne
- la photo après un aller-retour dans le VAE seul : la perte due à la compression, sans passer par le texte
- l'espèce de la photo la plus proche en partant d'une vraie photo : le plafond de la mesure « même espèce »
- le CLIP-score et la R-précision des vraies photos avec leur description : le plafond du générateur
- la photo face à l'image redessinée pour un oiseau d'une autre espèce : si l'accord restait aussi haut avec la
  mauvaise phrase, le texte n'y serait pour rien (images enregistrées par run_loop.py)

    python scripts/reperes_boucle.py --data_dir DATA --judge_ckpt clip_judge/best.pt --attr_ckpt attr_clf/best.pt \
        --vae_ckpt vae/vae.pt --loop_images loop/images --out_dir reperes
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore  # noqa: E402
from cubloop.metrics.generation import clip_score, r_precision  # noqa: E402
from cubloop.models.common import pm1_to_u8, u8_to_pm1  # noqa: E402
from cubloop.pipeline import LoopPipeline  # noqa: E402
from cubloop.utils.misc import save_json  # noqa: E402


def attribute_agreement(a, b, mask=None):
    """Part des attributs sur lesquels chaque ligne de a (Q, A) et chaque ligne de b (N, A) sont d'accord : (Q, N)."""
    a, b = a.float(), b.float()
    if mask is not None:
        a, b = a[:, mask], b[:, mask]
    return (a @ b.t() + (1 - a) @ (1 - b).t()) / a.size(1)


def mean_per_query(values, mask):
    """Moyenne de values (Q, N) sur les colonnes retenues par mask (Q, N), puis moyenne sur les requêtes."""
    m = mask.float()
    n = m.sum(1)
    keep = n > 0
    return float(((values * m).sum(1)[keep] / n[keep]).mean())


def wrong_sentence(judge, photos, species, folder, color):
    """Bonne phrase contre phrase d'un autre oiseau, sur les images enregistrées par run_loop.py.

    photos[k] et species[k] décrivent la photo d'entrée numéro k ; folder contient k_gen_pred.png, l'image redessinée."""
    files = sorted(glob.glob(os.path.join(folder, "*_gen_pred.png")))
    if not files:
        raise FileNotFoundError(f"aucune image *_gen_pred.png dans {folder}")
    k = [int(os.path.basename(f).split("_")[0]) for f in files]
    drawn = [torch.from_numpy(np.array(Image.open(f).convert("RGB"))).permute(2, 0, 1) for f in files]

    def judge_all(images):
        parts = [judge(torch.stack(images[s:s + 16])) for s in range(0, len(images), 16)]
        return torch.cat([e for e, _ in parts]), torch.cat([a for _, a in parts])

    (e_in, a_in), (e_out, a_out) = judge_all([photos(i) for i in k]), judge_all(drawn)
    cls = torch.tensor([species[i] for i in k], device=e_in.device)
    other = cls[:, None] != cls[None]
    measures = {"similarite": e_in @ e_out.t(), "attributs": attribute_agreement(a_in, a_out),
                "attributs_couleur": attribute_agreement(a_in, a_out, color)}
    return {"n_images": len(k), "n_especes": len(set(cls.tolist())),
            "bonne_phrase": {name: float(v.diag().mean()) for name, v in measures.items()},
            "phrase_d_une_autre_espece": {name: mean_per_query(v, other) for name, v in measures.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--judge_ckpt", required=True)
    ap.add_argument("--attr_ckpt", required=True)
    ap.add_argument("--vae_ckpt", default=None)
    ap.add_argument("--loop_images", default=None, help="dossier loop/images de run_loop.py")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_images", type=int, default=500, help="mêmes images d'entrée que run_loop.py (0 = toutes)")
    ap.add_argument("--vae_images", type=int, default=500, help="images passées dans le VAE")
    ap.add_argument("--num_pairs", type=int, default=10000, help="couples photo / description (comme eval_generator.py)")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out_dir, exist_ok=True)
    store = CUBStore(args.data_dir, in_memory=False)
    pipe = LoopPipeline(device, vae_ckpt=args.vae_ckpt, judge_ckpt=args.judge_ckpt, attr_ckpt=args.attr_ckpt,
                        amp=not args.no_amp, vocab_fingerprint=store.vocab.fingerprint())
    t0 = time.time()

    # même tirage que run_loop.py : les repères portent sur les mêmes images d'entrée
    gallery = [int(i) for i in store.indices(args.split) if store.captions[int(i)]]
    queries = gallery
    if args.max_images:
        rng = np.random.RandomState(args.seed)
        queries = sorted(rng.choice(gallery, size=min(args.max_images, len(gallery)), replace=False).tolist())
    position = {g: k for k, g in enumerate(gallery)}
    q = torch.tensor([position[i] for i in queries], device=device)

    t = getattr(pipe.attr, "thresholds", None)
    thresholds = torch.tensor(t if t is not None else [0.5] * 312, device=device).float()
    names = store.attr_names or []
    color = torch.tensor(["color" in n for n in names] if names else [True] * 312, device=device)

    def judge(images):
        """Représentation du juge et attributs présents pour un lot d'images uint8."""
        return pipe.judge_image(images).float(), pipe.attributes(images) >= thresholds

    emb, att = [], []
    for s in range(0, len(gallery), args.batch_size):
        e, a = judge(torch.stack([store.image_tensor(i) for i in gallery[s:s + args.batch_size]]))
        emb.append(e)
        att.append(a)
        if (s // args.batch_size) % 10 == 0:
            print(f"  photos : {min(s + args.batch_size, len(gallery))}/{len(gallery)} ({time.time() - t0:.0f} s)", flush=True)
    emb, att = torch.cat(emb), torch.cat(att)

    cls = torch.tensor([int(store.class_ids[i]) for i in gallery], device=device)
    itself = torch.zeros(len(queries), len(gallery), dtype=torch.bool, device=device)
    itself[torch.arange(len(queries), device=device), q] = True
    same = (cls[q][:, None] == cls[None]) & ~itself
    other = cls[q][:, None] != cls[None]
    sim = emb[q] @ emb.t()
    measures = {"similarite": sim, "attributs": attribute_agreement(att[q], att),
                "attributs_couleur": attribute_agreement(att[q], att, color)}

    out = {"n_images": len(queries), "n_galerie": len(gallery),
           "attributs_presents_par_photo": float(att.float().sum(1).mean())}
    out["photo_au_hasard_autre_espece"] = {k: mean_per_query(v, other) for k, v in measures.items()}
    out["photo_meme_espece"] = {k: mean_per_query(v, same) for k, v in measures.items()}
    # réponse constante : le vecteur d'attributs le plus courant, sans regarder l'image
    usual = (att.float().mean(0) >= 0.5)[None]
    out["reponse_constante"] = {"attributs": float(attribute_agreement(att[q], usual).mean()),
                                "attributs_couleur": float(attribute_agreement(att[q], usual, color).mean())}
    nearest = sim.masked_fill(itself, -1e9).argmax(1)
    out["plus_proche_voisin_meme_espece_vraie_photo"] = float((cls[nearest] == cls[q]).float().mean())

    if pipe.vae is not None and args.vae_images:
        rng = np.random.RandomState(args.seed)
        sub = rng.permutation(len(queries))[:args.vae_images].tolist()
        s_v, a_v, c_v, n_v = [], [], [], []
        for s in range(0, len(sub), 16):
            part = sub[s:s + 16]
            x = torch.stack([store.image_tensor(queries[k]) for k in part]).to(device)
            with torch.no_grad(), pipe.amp_ctx():
                rec = pm1_to_u8(pipe.vae.decode(pipe.vae.encode(u8_to_pm1(x))[0]))
            e, a = judge(rec)
            pos = q[torch.tensor(part, device=device)]
            s_v.append((e * emb[pos]).sum(1))
            a_v.append((a == att[pos]).float().mean(1))
            c_v.append((a == att[pos])[:, color].float().mean(1))
            scores = e @ emb.t()
            scores[torch.arange(len(part), device=device), pos] = -1e9
            n_v.append((cls[scores.argmax(1)] == cls[pos]).float())
            if (s // 16) % 5 == 0:
                print(f"  VAE : {min(s + 16, len(sub))}/{len(sub)} ({time.time() - t0:.0f} s)", flush=True)
        out["aller_retour_vae"] = {"n_images": len(sub), "similarite": float(torch.cat(s_v).mean()),
                                   "attributs": float(torch.cat(a_v).mean()),
                                   "attributs_couleur": float(torch.cat(c_v).mean()),
                                   "plus_proche_voisin_meme_espece": float(torch.cat(n_v).mean())}

    if args.loop_images:
        out["boucle_avec_la_mauvaise_phrase"] = wrong_sentence(
            judge, lambda k: store.image_tensor(queries[k]), [int(store.class_ids[i]) for i in queries],
            args.loop_images, color)

    if args.num_pairs:
        # mêmes couples que eval_generator.py, avec la vraie photo à la place de l'image générée
        pairs = [(i, c) for i in gallery for c in range(len(store.captions[i]))]
        np.random.RandomState(args.seed).shuffle(pairs)
        pairs = pairs[:args.num_pairs]
        txt = []
        for s in range(0, len(pairs), 256):
            txt.append(pipe.judge_text(torch.stack([store.encode_caption(store.captions[i][c])
                                                    for i, c in pairs[s:s + 256]])).float())
        txt = torch.cat(txt)
        img = emb[torch.tensor([position[i] for i, _ in pairs], device=device)]
        out["vraies_photos_et_descriptions"] = {
            "n_couples": len(pairs), "CLIP_score_judge": clip_score(img, txt),
            "R_precision_judge": r_precision(img, txt, [i for i, _ in pairs], seed=args.seed)}

    out["seconds"] = round(time.time() - t0, 1)
    save_json(out, os.path.join(args.out_dir, "reperes.json"))
    for k, v in out.items():
        print(k, ":", v)


if __name__ == "__main__":
    main()
