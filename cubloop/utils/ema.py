"""Moyenne mobile exponentielle (EMA) des poids, utilisée pour le U-Net de diffusion."""

import copy

import torch


class EMA:
    def __init__(self, model, decay=0.9999, warmup=True):
        self.decay = decay
        self.warmup = warmup
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def current_decay(self, step):
        if not self.warmup:
            return self.decay
        return min(self.decay, (1 + step) / (10 + step))

    @torch.no_grad()
    def update(self, model, step):
        d = self.current_decay(step)
        ema_p = list(self.model.parameters())
        src = [p.detach() for p in model.parameters()]
        if hasattr(torch, "_foreach_mul_"):   # version groupée, bien plus rapide sur GPU
            torch._foreach_mul_(ema_p, d)
            torch._foreach_add_(ema_p, src, alpha=1.0 - d)
        else:
            for e, p in zip(ema_p, src):
                e.mul_(d).add_(p, alpha=1.0 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)

    def state_dict(self):
        return self.model.state_dict()

    def load_state_dict(self, sd):
        self.model.load_state_dict(sd)
