"""Checkpoints reprenables.

Sur Kaggle, une session dure au plus 12 h et /kaggle/input est en lecture seule. On écrit donc
toujours dans out_dir (/kaggle/working/...). Pour reprendre dans une nouvelle session (ou sur
un autre compte), on ajoute la sortie de la session précédente comme « input » et on
passe son chemin avec --init_from.
"""

import glob
import os

import torch


def save_checkpoint(state, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # anciennes versions de PyTorch sans weights_only
        return torch.load(path, map_location=map_location)


def resolve_ckpt(path_or_dir, names=("last.pt", "best.pt")):
    """Accepte un fichier .pt ou un dossier (cherche last.pt puis best.pt, aussi dans les sous-dossiers)."""
    if path_or_dir is None:
        return None
    if os.path.isfile(path_or_dir):
        return path_or_dir
    if os.path.isdir(path_or_dir):
        for name in names:
            p = os.path.join(path_or_dir, name)
            if os.path.isfile(p):
                return p
        for name in names:
            hits = sorted(glob.glob(os.path.join(path_or_dir, "**", name), recursive=True))
            if hits:
                return hits[0]
    return None


def find_resume(out_dir, init_from=None):
    """Priorité : last.pt dans out_dir (même session), sinon --init_from (session précédente)."""
    own = os.path.join(out_dir, "last.pt")
    if os.path.isfile(own):
        return own
    return resolve_ckpt(init_from, names=("last.pt",))
