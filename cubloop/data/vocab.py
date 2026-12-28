"""Tokenisation et vocabulaire partagés par CLIP-CUB, les captioners et la diffusion."""

import hashlib
import re
from collections import Counter

_TOKEN_RE = re.compile(r"\w+")


def tokenize(text: str):
    """Même nettoyage qu'AttnGAN / DF-GAN : minuscules, mots alphanumériques, ASCII uniquement."""
    text = text.replace("��", " ").lower()
    toks = _TOKEN_RE.findall(text)
    toks = [t.encode("ascii", "ignore").decode("ascii") for t in toks]
    return [t for t in toks if t]


class Vocab:
    PAD, BOS, EOS, UNK = 0, 1, 2, 3
    SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

    def __init__(self, itos):
        assert itos[:4] == self.SPECIALS, "les 4 premiers tokens doivent être les tokens spéciaux"
        self.itos = list(itos)
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    @classmethod
    def build(cls, token_lists, min_freq=3):
        counter = Counter()
        for toks in token_lists:
            counter.update(toks)
        words = [w for w, c in counter.items() if c >= min_freq and w not in cls.SPECIALS]
        words.sort(key=lambda w: (-counter[w], w))
        return cls(cls.SPECIALS + words)

    def __len__(self):
        return len(self.itos)

    def encode(self, tokens, max_len):
        """[<bos>] + mots (tronqués) + [<eos>], complété par <pad> jusqu'à max_len."""
        ids = [self.stoi.get(t, self.UNK) for t in tokens][: max_len - 2]
        ids = [self.BOS] + ids + [self.EOS]
        return ids + [self.PAD] * (max_len - len(ids))

    def decode(self, ids):
        out = []
        for i in ids:
            i = int(i)
            if i == self.EOS:
                break
            if i in (self.PAD, self.BOS):
                continue
            out.append(self.itos[i] if 0 <= i < len(self.itos) else "<unk>")
        return out

    def decode_str(self, ids):
        return " ".join(self.decode(ids))

    def fingerprint(self):
        """Empreinte pour vérifier que tous les modèles utilisent le même vocabulaire."""
        return hashlib.md5("\n".join(self.itos).encode("utf-8")).hexdigest()[:12]
