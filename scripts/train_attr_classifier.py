"""Évaluateur : classifieur des 312 attributs (ResNet-50), entraîné sur les espèces du train.

    python scripts/train_attr_classifier.py --data_dir /kaggle/input/cub-data --out_dir /kaggle/working/attr_clf
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore, ImageDataset  # noqa: E402
from cubloop.models.captioner import attr_loss  # noqa: E402
from cubloop.models.evaluators import AttributeClassifier  # noqa: E402
from cubloop.utils.ckpt import save_checkpoint  # noqa: E402
from cubloop.utils.misc import AverageMeter, TimeBudget, autocast_ctx, make_scaler, save_json, seed_everything, warmup_cosine  # noqa: E402


@torch.no_grad()
def predict(model, store, split, device, amp=True, batch_size=128, workers=2):
    ds = ImageDataset(store, split, augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    model.eval()
    P, Y, W = [], [], []
    for b in loader:
        with autocast_ctx(device, amp):
            P.append(torch.sigmoid(model(b["image"].to(device)).float()).cpu())
        Y.append(b["attrs"])
        W.append(b["attr_w"])
    return torch.cat(P).numpy(), torch.cat(Y).numpy(), torch.cat(W).numpy()


def attr_metrics(P, Y, W, thresholds=None):
    """mAP sur les attributs (annotations fiables uniquement) et accuracy équilibrée moyenne."""
    from sklearn.metrics import average_precision_score
    aps, baccs, best_t = [], [], []
    for a in range(Y.shape[1]):
        m = W[:, a] > 0
        y, p = Y[m, a], P[m, a]
        if m.sum() < 5 or y.min() == y.max():
            best_t.append(0.5)
            continue
        aps.append(average_precision_score(y, p))
        if thresholds is None:
            cands = np.linspace(0.05, 0.95, 19)
            scores = [0.5 * (((p >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) +
                             ((p < t) & (y == 0)).sum() / max(1, (y == 0).sum())) for t in cands]
            best_t.append(float(cands[int(np.argmax(scores))]))
            baccs.append(max(scores))
        else:
            t = thresholds[a]
            baccs.append(0.5 * (((p >= t) & (y == 1)).sum() / max(1, (y == 1).sum()) +
                                ((p < t) & (y == 0)).sum() / max(1, (y == 0).sum())))
    mean_ap = float(np.mean(aps)) * 100 if aps else 0.0
    mean_bacc = float(np.mean(baccs)) * 100 if baccs else 0.0
    return {"mAP": mean_ap, "balanced_acc": mean_bacc, "n_attrs_scored": len(aps)}, best_t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--time_budget_hours", type=float, default=11.3)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp
    os.makedirs(args.out_dir, exist_ok=True)
    budget = TimeBudget(args.time_budget_hours)
    store = CUBStore(args.data_dir)
    if store.attr_weights.sum() == 0:
        raise ValueError("pas d'attributs dans le cache : il faut attributes/image_attribute_labels.txt")
    ds = ImageDataset(store, "train", augment=True, scale=(0.7, 1.0))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    model = AttributeClassifier(args.backbone, pretrained=not args.no_pretrained).to(device)
    model = model.to(memory_format=torch.channels_last)
    params = [{"params": model.backbone.parameters(), "lr": args.lr * 0.1},
              {"params": model.head.parameters(), "lr": args.lr}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    base = [g["lr"] for g in opt.param_groups]
    total = args.epochs * len(loader)
    scaler = make_scaler(device, amp)
    step, best = 0, -1.0
    for epoch in range(args.epochs):
        model.train()
        meter = AverageMeter()
        for b in loader:
            f = warmup_cosine(step, 200, total, 0.02)
            for g, lr0 in zip(opt.param_groups, base):
                g["lr"] = lr0 * f
            images = b["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            with autocast_ctx(device, amp):
                logits = model(images)
            loss = attr_loss(logits, b["attrs"].to(device), b["attr_w"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            meter.update(loss.item())
        P, Y, W = predict(model, store, "val", device, amp, workers=min(2, args.workers))
        m, thr = attr_metrics(P, Y, W)
        print(f"epoch {epoch} loss {meter.avg:.4f} | val {m}", flush=True)
        if m["mAP"] > best or epoch == 0:
            best = m["mAP"]
            save_checkpoint({"model": model.state_dict(), "cfg": model.cfg, "thresholds": thr, "metrics": m,
                             "epoch": epoch}, os.path.join(args.out_dir, "best.pt"))
        if budget.exceeded():
            break
    from cubloop.utils.ckpt import load_checkpoint
    ck = load_checkpoint(os.path.join(args.out_dir, "best.pt"))
    model.load_state_dict(ck["model"])
    P, Y, W = predict(model, store, "test", device, amp, workers=min(2, args.workers))
    test_m, _ = attr_metrics(P, Y, W, ck["thresholds"])
    print(f"test (espèces jamais vues) : {test_m}")
    save_json({"val": ck["metrics"], "test": test_m}, os.path.join(args.out_dir, "metrics.json"))


if __name__ == "__main__":
    main()
