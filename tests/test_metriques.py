"""Les métriques de captioning du projet donnent-elles les mêmes valeurs que l'implémentation de référence ?

BLEU-1 à 4, ROUGE-L et CIDEr-D sont réécrits en Python pur dans cubloop/metrics/captioning.py. On les compare à
pycocoevalcap (le code de coco-caption) sur des phrases tirées au hasard, longueurs et répétitions comprises.

    pip install pycocoevalcap
    python tests/test_metriques.py
"""

import os
import random
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pycocoevalcap.bleu.bleu import Bleu  # noqa: E402
from pycocoevalcap.cider.cider import Cider  # noqa: E402
from pycocoevalcap.rouge.rouge import Rouge  # noqa: E402

from cubloop.metrics.captioning import CiderD, caption_metrics  # noqa: E402

WORDS = ("this bird has wings that are blue black white brown and a yellow belly with short pointed bill the is small "
         "grey crown long neck red eye").split()


def corpus(rng, n_images, n_refs=10):
    """Phrases proches les unes des autres, comme dans CUB : une base commune, puis des mots changés au hasard."""
    hyps, refs = [], []
    for _ in range(n_images):
        base = rng.choices(WORDS, k=rng.randint(4, 16))

        def variant():
            words = [w if rng.random() > 0.3 else rng.choice(WORDS) for w in base]
            return words[: rng.randint(3, len(words))]

        refs.append([variant() for _ in range(n_refs)])
        hyps.append(variant())
    return hyps, refs


def reference(hyps, refs):
    gts = {i: [" ".join(r) for r in rs] for i, rs in enumerate(refs)}
    res = {i: [" ".join(h)] for i, h in enumerate(hyps)}
    bleu, _ = Bleu(4).compute_score(gts, res, verbose=0)
    cider, per_image = Cider().compute_score(gts, res)
    return {**{f"BLEU-{k + 1}": bleu[k] for k in range(4)}, "ROUGE-L": Rouge().compute_score(gts, res)[0],
            "CIDEr-D": cider}, per_image


def main():
    rng, worst = random.Random(0), 0.0
    for trial in range(20):
        hyps, refs = corpus(rng, n_images=rng.randint(5, 80))
        ours, (theirs, per_image) = caption_metrics(hyps, refs), reference(hyps, refs)
        for name, value in theirs.items():
            gap = abs(ours[name] - float(value))
            worst = max(worst, gap)
            assert gap < 1e-6, f"essai {trial}, {name} : {ours[name]} au lieu de {value}"
        assert np.allclose(CiderD(refs).compute(hyps, refs)[1], per_image, atol=1e-6)
    print(f"MÉTRIQUES OK : 20 corpus, écart maximal {worst:.1e} avec pycocoevalcap")


if __name__ == "__main__":
    main()
