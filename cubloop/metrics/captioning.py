"""Métriques de captioning en Python pur (même définition que coco-caption).

- CiderD : CIDEr-D (Vedantam et al.), utilisé comme récompense du SCST et pour l'évaluation
- corpus_bleu : BLEU-1..4 au niveau du corpus, longueur de référence « la plus proche »
- rouge_l : ROUGE-L (beta = 1,2)
METEOR et SPICE demandent Java : voir scripts/eval_captioner.py (pycocoevalcap, optionnel).
"""

import math
from collections import Counter, defaultdict

import numpy as np


def _ngrams(words, n=4):
    counts = Counter()
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            counts[tuple(words[i:i + k])] += 1
    return counts


class CiderD:
    def __init__(self, refs_corpus, n=4, sigma=6.0):
        """refs_corpus : pour chaque image, la liste de ses descriptions de référence (listes de mots).
        Les fréquences documentaires (df) sont calculées sur ce corpus."""
        self.n = n
        self.sigma = sigma
        self.df = defaultdict(float)
        for refs in refs_corpus:
            seen = set()
            for r in refs:
                seen.update(_ngrams(r, n).keys())
            for ng in seen:
                self.df[ng] += 1
        self.ref_len = math.log(float(max(1, len(refs_corpus))))

    def _vec(self, counts):
        vec = [defaultdict(float) for _ in range(self.n)]
        norm = [0.0] * self.n
        length = 0
        for ng, tf in counts.items():
            k = len(ng) - 1
            df = math.log(max(1.0, self.df.get(ng, 0.0)))
            vec[k][ng] = float(tf) * (self.ref_len - df)
            norm[k] += vec[k][ng] ** 2
            if k == 1:   # comme coco-caption : la longueur compte les bigrammes
                length += tf
        return vec, [math.sqrt(x) for x in norm], length

    def prepare_refs(self, refs):
        return [self._vec(_ngrams(r, self.n)) for r in refs]

    def _sim(self, hyp, ref):
        vh, nh, lh = hyp
        vr, nr, lr = ref
        delta = float(lh - lr)
        val = np.zeros(self.n)
        for k in range(self.n):
            for ng, w in vh[k].items():
                if ng in vr[k]:
                    val[k] += min(w, vr[k][ng]) * vr[k][ng]
            if nh[k] != 0 and nr[k] != 0:
                val[k] /= nh[k] * nr[k]
            val[k] *= math.exp(-(delta ** 2) / (2 * self.sigma ** 2))
        return val

    def score(self, hyp_words, prepared_refs):
        hyp = self._vec(_ngrams(hyp_words, self.n))
        total = np.zeros(self.n)
        for ref in prepared_refs:
            total += self._sim(hyp, ref)
        return float(np.mean(total) / max(1, len(prepared_refs)) * 10.0)

    def compute(self, hyps, refs):
        scores = np.array([self.score(h, self.prepare_refs(r)) for h, r in zip(hyps, refs)])
        return float(scores.mean()) if len(scores) else 0.0, scores


def corpus_bleu(hyps, refs, max_n=4):
    correct = [0] * max_n
    guess = [0] * max_n
    hyp_len = ref_len = 0
    for h, rs in zip(hyps, refs):
        hc = _ngrams(h, max_n)
        max_ref = Counter()
        for r in rs:
            for ng, c in _ngrams(r, max_n).items():
                max_ref[ng] = max(max_ref[ng], c)
        for ng, c in hc.items():
            correct[len(ng) - 1] += min(c, max_ref.get(ng, 0))
        for k in range(max_n):
            guess[k] += max(0, len(h) - k)
        hyp_len += len(h)
        ref_len += min((abs(len(r) - len(h)), len(r)) for r in rs)[1]
    tiny, small = 1e-15, 1e-9
    out = {}
    log_sum = 0.0
    for k in range(max_n):
        log_sum += math.log((correct[k] + tiny) / (guess[k] + small))
        bp = 1.0 if hyp_len > ref_len else math.exp(1 - ref_len / max(hyp_len, 1))
        out[f"BLEU-{k + 1}"] = bp * math.exp(log_sum / (k + 1))
    return out


def _lcs(a, b):
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyps, refs, beta=1.2):
    scores = []
    for h, rs in zip(hyps, refs):
        precs, recs = [], []
        for r in rs:
            l = _lcs(h, r)
            precs.append(l / max(1, len(h)))
            recs.append(l / max(1, len(r)))
        p, r = max(precs), max(recs)
        scores.append(((1 + beta ** 2) * p * r) / (r + beta ** 2 * p) if p > 0 and r > 0 else 0.0)
    return float(np.mean(scores)) if scores else 0.0


def caption_metrics(hyps, refs):
    """hyps : liste de listes de mots ; refs : liste de listes de références."""
    out = corpus_bleu(hyps, refs)
    out["ROUGE-L"] = rouge_l(hyps, refs)
    out["CIDEr-D"], _ = CiderD(refs).compute(hyps, refs)
    return out


def try_coco_metrics(hyps, refs):
    """METEOR et SPICE via pycocoevalcap si Java est disponible (sinon dictionnaire vide)."""
    out = {}
    try:
        from pycocoevalcap.meteor.meteor import Meteor
        gts = {i: [" ".join(r) for r in rs] for i, rs in enumerate(refs)}
        res = {i: [" ".join(h)] for i, h in enumerate(hyps)}
        out["METEOR"], _ = Meteor().compute_score(gts, res)
    except Exception as e:  # noqa: BLE001
        out["METEOR_error"] = str(e)[:200]
    try:
        from pycocoevalcap.spice.spice import Spice
        gts = {i: [" ".join(r) for r in rs] for i, rs in enumerate(refs)}
        res = {i: [" ".join(h)] for i, h in enumerate(hyps)}
        out["SPICE"], _ = Spice().compute_score(gts, res)
    except Exception as e:  # noqa: BLE001
        out["SPICE_error"] = str(e)[:200]
    return out
