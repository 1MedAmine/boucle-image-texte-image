"""Analyse des sorties de l'évaluation : les écarts sont-ils réels, et les phrases sont-elles variées ?

    python scripts/analyse_boucle.py --loop_dir loop --captions_dir eval_captioner --out_dir analyse

À partir de loop/per_image.csv (scripts/run_loop.py) :
- écart entre description générée et description humaine, image par image, avec un intervalle à 95 %.
  Les photos d'une même espèce se ressemblent : on tire donc au hasard des espèces entières (bootstrap par espèce)
- test exact de McNemar sur « la photo la plus proche est de la même espèce »
- espèces toujours ou jamais retrouvées
- nombre de phrases différentes

À partir de eval_captioner/pred_*.json (scripts/eval_captioner.py), pour chaque modèle et chaque décodage :
- part des phrases qui commencent par le même moule, comparée aux descriptions humaines des mêmes photos

Ni GPU ni PyTorch : NumPy suffit.
"""

import argparse
import csv
import glob
import json
import math
import os
from collections import Counter, defaultdict

import numpy as np

TEMPLATE = "this bird has wings that are"


def bootstrap_ci(diff, groups, n_boot, rng):
    """Intervalle à 95 % de la moyenne de diff, en retirant des groupes entiers avec remise."""
    names = sorted(set(groups))
    groups = np.asarray(groups)
    sums = np.array([diff[groups == g].sum() for g in names])
    counts = np.array([(groups == g).sum() for g in names])
    draw = rng.integers(0, len(names), size=(n_boot, len(names)))
    means = sums[draw].sum(1) / counts[draw].sum(1)
    return [float(q) for q in np.quantile(means, [0.025, 0.975])]


def mcnemar_exact(a, b):
    """p-valeur bilatérale : parmi les images où un seul des deux réussit, chacun gagne-t-il une fois sur deux ?"""
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n, k = only_a + only_b, min(only_a, only_b)
    p = 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    return {"seulement_generee": only_a, "seulement_humaine": only_b, "p": p}


def sentence_stats(sentences):
    return {"n": len(sentences), "differentes": len(set(sentences)),
            "part_du_moule": sum(s.startswith(TEMPLATE) for s in sentences) / len(sentences)}


def analyse_loop(path, n_boot, rng):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    species = [r["species"] for r in rows]

    def col(name):
        return np.array([float(r[name]) for r in rows])

    measures = {
        "similarite": (col("sim_input_pred"), col("sim_input_gt")),
        "attributs": (col("attr_agree_pred"), col("attr_agree_gt")),
        "attributs_couleur": (col("color_attr_agree_pred"), col("color_attr_agree_gt")),
        "meme_espece": (col("nn_same_species_pred"), col("nn_same_species_gt")),
        "source_top10": ((col("rank_source_pred") <= 10).astype(float), (col("rank_source_gt") <= 10).astype(float)),
    }
    out = {"n_images": len(rows), "n_especes": len(set(species)), "mesures": {}}
    for name, (pred, human) in measures.items():
        out["mesures"][name] = {"generee": float(pred.mean()), "humaine": float(human.mean()),
                                "ecart": float((pred - human).mean()),
                                "intervalle_95": bootstrap_ci(pred - human, species, n_boot, rng)}
    pred, human = measures["meme_espece"]
    out["mcnemar_meme_espece"] = mcnemar_exact(pred > 0.5, human > 0.5)

    found = defaultdict(list)
    for s, ok in zip(species, pred):
        found[s].append(int(ok))
    out["especes_jamais_retrouvees"] = sum(sum(v) == 0 for v in found.values())
    best = sorted(found.items(), key=lambda kv: (-sum(kv[1]) / len(kv[1]), -len(kv[1])))[:5]
    out["especes_les_mieux_retrouvees"] = {s: f"{sum(v)}/{len(v)}" for s, v in best}
    out["phrases"] = sentence_stats([r["pred_caption"] for r in rows])
    return out


def analyse_captions(folder):
    out, human = {}, None
    for path in sorted(glob.glob(os.path.join(folder, "pred_*.json"))):
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        out[os.path.basename(path)[len("pred_"):-len(".json")]] = sentence_stats([d["pred"] for d in items])
        if human is None:
            human = [ref for d in items for ref in d["refs"]]
    if human:
        n_words = len(TEMPLATE.split())
        starts = Counter(" ".join(s.split()[:n_words]) for s in human)
        out["descriptions_humaines"] = {**sentence_stats(human), "debuts_les_plus_frequents": {
            s: n / len(human) for s, n in starts.most_common(3)}}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loop_dir", default=None, help="sortie de run_loop.py (per_image.csv)")
    ap.add_argument("--captions_dir", default=None, help="sortie de eval_captioner.py (pred_*.json)")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not (args.loop_dir or args.captions_dir):
        ap.error("donner --loop_dir, --captions_dir ou les deux")

    result = {"moule": TEMPLATE}
    if args.loop_dir:
        result["boucle"] = analyse_loop(os.path.join(args.loop_dir, "per_image.csv"), args.n_boot,
                                        np.random.default_rng(args.seed))
    if args.captions_dir:
        result["captioners"] = analyse_captions(args.captions_dir)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "analyse.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"analyse -> {path}")


if __name__ == "__main__":
    main()
