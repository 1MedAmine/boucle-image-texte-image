"""Petits utilitaires communs : seed, logs, planning du learning rate, budget de temps."""

import csv
import json
import math
import os
import random
import time

import numpy as np
import torch


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # tailles d'entrée fixes partout : cuDNN choisit les algorithmes de convolution les plus rapides
    torch.backends.cudnn.benchmark = True


def save_json(obj, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def count_params(model, trainable_only=False):
    return sum(p.numel() for p in model.parameters() if (p.requires_grad or not trainable_only))


def warmup_cosine(step, warmup, total, min_ratio=0.0):
    """Facteur multiplicatif du learning rate : montée linéaire puis décroissance cosinus."""
    if step < warmup:
        return (step + 1) / max(1, warmup)
    if total <= warmup:
        return 1.0
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def warmup_constant(step, warmup):
    return min(1.0, (step + 1) / max(1, warmup))


def param_groups(model, weight_decay, lr, extra_no_decay=()):
    """Sépare les paramètres avec / sans weight decay (biais, normalisations, embeddings)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "pos" in name or name.endswith(".bias") or any(k in name for k in extra_no_decay) \
                or "embed" in name.lower() or ".tok." in name or name.startswith("tok.") or "logit_scale" in name:
            no_decay.append(p)
        else:
            decay.append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay, "lr": lr})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0, "lr": lr})
    return groups


class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(self, value, n=1):
        self.sum += float(value) * n
        self.count += n

    @property
    def avg(self):
        return self.sum / max(1, self.count)


class TimeBudget:
    """Arrête proprement l'entraînement avant la limite de 12 h des sessions Kaggle.

    Si la variable d'environnement CUBLOOP_SESSION_START est définie (fait par les notebooks), le budget est
    compté depuis le début de la session : plusieurs scripts enchaînés ne dépassent donc pas 12 h au total
    (sur Kaggle, une session coupée par la limite perd ses sorties)."""

    def __init__(self, hours):
        start = os.environ.get("CUBLOOP_SESSION_START")
        self.start = float(start) if start else time.time()
        self.limit = hours * 3600.0 if hours and hours > 0 else None

    def elapsed_hours(self):
        return (time.time() - self.start) / 3600.0

    def exceeded(self):
        return self.limit is not None and (time.time() - self.start) > self.limit


class CSVLogger:
    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = list(fieldnames)
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        new = not os.path.exists(path)
        self.f = open(path, "a", newline="", encoding="utf-8")
        self.w = csv.DictWriter(self.f, fieldnames=self.fieldnames, extrasaction="ignore")
        if new:
            self.w.writeheader()

    def log(self, row):
        self.w.writerow(row)
        self.f.flush()

    def close(self):
        self.f.close()


def autocast_ctx(device, enabled=True):
    """fp16 sur GPU (le T4 ne gère pas le bf16), rien sur CPU."""
    if device.type == "cuda" and enabled:
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    return torch.autocast(device_type="cpu", enabled=False)


def make_scaler(device, enabled=True):
    use = device.type == "cuda" and enabled
    try:
        return torch.amp.GradScaler("cuda", enabled=use)
    except (AttributeError, TypeError):  # anciennes versions de PyTorch
        return torch.cuda.amp.GradScaler(enabled=use)


def infinite_loader(loader, sampler=None):
    epoch = 0
    while True:
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


def fmt_time(seconds):
    seconds = int(seconds)
    return f"{seconds // 3600:d}h{(seconds % 3600) // 60:02d}m{seconds % 60:02d}s"
