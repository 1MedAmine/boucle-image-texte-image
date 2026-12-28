"""Datasets PyTorch construits sur le cache produit par scripts/prepare_data.py.

Le cache contient :
- images_256.npy : toutes les images recadrées, uint8 (N, 256, 256, 3)
- meta.pkl       : métadonnées (clé, espèce, split, descriptions, attributs), vocabulaire, noms des attributs
"""

import math
import os
import pickle
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .vocab import Vocab

# poids donnés aux annotations d'attributs selon la certitude de l'annotateur
# (1 = pas visible, 2 = au hasard, 3 = probablement, 4 = sûr)
CERTAINTY_WEIGHTS = np.array([0.0, 0.0, 0.5, 1.0, 1.0], dtype=np.float32)


class CUBStore:
    def __init__(self, data_dir, in_memory=True):
        with open(os.path.join(data_dir, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        self.meta = meta
        self.records = meta["records"]
        self.vocab = Vocab(meta["vocab_itos"])
        self.max_len = meta["max_len"]
        self.attr_names = meta.get("attr_names")
        self.class_names = meta.get("class_names")
        arr = np.load(os.path.join(data_dir, "images_256.npy"), mmap_mode="r")
        self.images = np.array(arr) if in_memory else arr
        self.image_size = self.images.shape[1]
        self.class_ids = np.array([r["class_id"] for r in self.records], dtype=np.int64)
        self.splits = np.array([r["split"] for r in self.records])
        has_attr = "attrs" in self.records[0]
        n = len(self.records)
        self.attrs = np.stack([r["attrs"] for r in self.records]).astype(np.float32) if has_attr \
            else np.zeros((n, 312), np.float32)
        self.attr_weights = CERTAINTY_WEIGHTS[np.stack([r["attr_cert"] for r in self.records])] if has_attr \
            else np.zeros((n, 312), np.float32)
        self.captions = [r["captions"] for r in self.records]

    def indices(self, split):
        if split == "trainval":
            mask = np.isin(self.splits, ["train", "val"])
        elif split == "all":
            mask = np.ones(len(self.records), dtype=bool)
        else:
            mask = self.splits == split
        return np.nonzero(mask)[0]

    def encode_caption(self, tokens):
        return torch.tensor(self.vocab.encode(tokens, self.max_len), dtype=torch.long)

    def image_tensor(self, i):
        return torch.from_numpy(np.array(self.images[i])).permute(2, 0, 1).contiguous()


def augment_u8(img, flip=True, scale=(0.85, 1.0)):
    """Augmentations légères sur un tenseur uint8 (3, H, W) : miroir + recadrage aléatoire redimensionné."""
    if flip and random.random() < 0.5:
        img = img.flip(-1)
    if scale is not None and scale[0] < 1.0:
        _, H, W = img.shape
        s = random.uniform(scale[0], scale[1])
        ch, cw = max(8, int(round(H * math.sqrt(s)))), max(8, int(round(W * math.sqrt(s))))
        if ch < H or cw < W:
            top = random.randint(0, H - ch)
            left = random.randint(0, W - cw)
            crop = img[:, top:top + ch, left:left + cw].unsqueeze(0).float()
            img = F.interpolate(crop, size=(H, W), mode="bilinear", align_corners=False, antialias=True)[0]
            img = img.round().clamp(0, 255).to(torch.uint8)
    return img


class ImageCaptionDataset(Dataset):
    """(image, description) pour CLIP-CUB et les captioners.

    caption_mode :
      - "random" : une description tirée au hasard à chaque passage (1 exemple par image)
      - "pairs"  : chaque couple (image, description) est un exemple (10 par image)
      - "first"  : toujours la première description (validation reproductible)
    """

    def __init__(self, store: CUBStore, split, caption_mode="random", augment=True, scale=(0.85, 1.0)):
        self.store = store
        self.idx = [int(i) for i in store.indices(split) if len(store.captions[int(i)]) > 0]
        self.caption_mode = caption_mode
        self.augment = augment
        self.scale = scale
        if caption_mode == "pairs":
            self.items = [(i, c) for i in self.idx for c in range(len(store.captions[i]))]
        else:
            self.items = [(i, None) for i in self.idx]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, k):
        i, c = self.items[k]
        caps = self.store.captions[i]
        if c is None:
            c = 0 if self.caption_mode == "first" else random.randrange(len(caps))
        img = self.store.image_tensor(i)
        if self.augment:
            img = augment_u8(img, flip=True, scale=self.scale)
        return {
            "image": img,
            "tokens": self.store.encode_caption(caps[c]),
            "class_id": int(self.store.class_ids[i]),
            "attrs": torch.from_numpy(self.store.attrs[i]),
            "attr_w": torch.from_numpy(self.store.attr_weights[i]),
            "index": i,
        }


class ImageDataset(Dataset):
    """Images seules (VAE, classifieur d'attributs, FID)."""

    def __init__(self, store: CUBStore, split, augment=True, crop=None, scale=None, indices=None):
        self.store = store
        self.idx = [int(i) for i in (indices if indices is not None else store.indices(split))]
        self.augment = augment
        self.crop = crop
        self.scale = scale

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        img = self.store.image_tensor(i)
        if self.augment:
            img = augment_u8(img, flip=True, scale=self.scale)
        if self.crop is not None and self.crop < img.shape[-1]:
            _, H, W = img.shape
            top = random.randint(0, H - self.crop) if self.augment else (H - self.crop) // 2
            left = random.randint(0, W - self.crop) if self.augment else (W - self.crop) // 2
            img = img[:, top:top + self.crop, left:left + self.crop]
        return {"image": img, "attrs": torch.from_numpy(self.store.attrs[i]),
                "attr_w": torch.from_numpy(self.store.attr_weights[i]),
                "class_id": int(self.store.class_ids[i]), "index": i}


class LatentCaptionDataset(Dataset):
    """Latents VAE pré-calculés (original + miroir) + une description au hasard, pour la diffusion."""

    def __init__(self, store: CUBStore, latents, split="train"):
        self.store = store
        pos = {int(r): k for k, r in enumerate(latents["indices"].tolist())}
        self.idx = [int(i) for i in store.indices(split) if int(i) in pos and len(store.captions[int(i)]) > 0]
        self.pos = pos
        self.mean = latents["mean"]      # (N, 2, C, h, w) fp16
        self.logvar = latents["logvar"]  # (N, 2, C, h, w) fp16

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        i = self.idx[k]
        p = self.pos[i]
        f = random.randrange(self.mean.shape[1])
        caps = self.store.captions[i]
        return {
            "mean": self.mean[p, f].float(),
            "logvar": self.logvar[p, f].float(),
            "tokens": self.store.encode_caption(random.choice(caps)),
            "index": i,
        }
