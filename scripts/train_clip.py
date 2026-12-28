"""Étape 1a : entraîne CLIP-CUB (variant main) ou le CLIP juge (variant judge). 1 GPU suffit.

    python scripts/train_clip.py --data_dir /kaggle/input/cub-data --out_dir /kaggle/working/clip_main --variant main
    python scripts/train_clip.py --data_dir ... --out_dir /kaggle/working/clip_judge --variant judge --seed 1
"""

import argparse
import os
import sys
import time

import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore, ImageCaptionDataset  # noqa: E402
from cubloop.models.clip_cub import CLIPCUB, clip_loss, default_clip_config, retrieval_metrics  # noqa: E402
from cubloop.utils.ckpt import find_resume, load_checkpoint, save_checkpoint  # noqa: E402
from cubloop.utils.misc import (AverageMeter, CSVLogger, TimeBudget, autocast_ctx, make_scaler,  # noqa: E402
                                param_groups, save_json, seed_everything, warmup_cosine)


@torch.no_grad()
def embed_split(model, store, split, device, batch_size=256, workers=2, amp=True):
    ds = ImageCaptionDataset(store, split, caption_mode="first", augment=False)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers)
    model.eval()
    I, T = [], []
    for b in loader:
        with autocast_ctx(device, amp):
            I.append(model.encode_image(b["image"].to(device)))
            T.append(model.encode_text(b["tokens"].to(device)))
    return torch.cat(I), torch.cat(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--variant", choices=["main", "judge"], default="main")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_steps", type=int, default=300)
    ap.add_argument("--alpha", type=float, default=0.3, help="part de la cible répartie sur la même espèce")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true", help="debug hors ligne uniquement")
    ap.add_argument("--time_budget_hours", type=float, default=11.3)
    ap.add_argument("--init_from", default=None, help="checkpoint d'une session précédente à reprendre")
    ap.add_argument("--max_steps", type=int, default=0, help="debug : arrêter après N itérations")
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp
    os.makedirs(args.out_dir, exist_ok=True)
    budget = TimeBudget(args.time_budget_hours)

    store = CUBStore(args.data_dir)
    vocab = store.vocab
    train_ds = ImageCaptionDataset(store, "train", caption_mode="random", augment=True)
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers,
                        drop_last=True, pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    cfg = default_clip_config(args.variant)
    model = CLIPCUB(len(vocab), store.max_len, cfg, pretrained=not args.no_pretrained).to(device)
    model = model.to(memory_format=torch.channels_last)

    backbone_ids = {id(p) for p in model.image_backbone.parameters()}
    groups = []
    for g in param_groups(model, args.weight_decay, args.lr):
        bb = [p for p in g["params"] if id(p) in backbone_ids]
        rest = [p for p in g["params"] if id(p) not in backbone_ids]
        if bb:
            groups.append({"params": bb, "weight_decay": g["weight_decay"], "lr": args.lr_backbone})
        if rest:
            groups.append({"params": rest, "weight_decay": g["weight_decay"], "lr": args.lr})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98), eps=1e-6)
    steps_per_epoch = max(1, len(loader))
    total = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: warmup_cosine(s, args.warmup_steps, total, 0.02))
    scaler = make_scaler(device, amp)

    start_epoch, step, best = 0, 0, -1.0
    resume = find_resume(args.out_dir, args.init_from)
    if resume:
        ck = load_checkpoint(resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck.get("best", -1.0)
        print(f"reprise depuis {resume} (epoch {start_epoch}, step {step})")

    meta = {"cfg": cfg, "vocab_size": len(vocab), "max_len": store.max_len,
            "vocab_fingerprint": vocab.fingerprint(), "variant": args.variant}
    log = CSVLogger(os.path.join(args.out_dir, "log.csv"), ["epoch", "step", "loss", "lr", "scale", "i2t_R@1",
                                                             "t2i_R@1", "mean_R@1", "elapsed_h"])
    print(f"CLIP-CUB {args.variant} | {sum(p.numel() for p in model.parameters()) / 1e6:.1f} M paramètres | "
          f"{len(train_ds)} images d'entraînement | {steps_per_epoch} itérations/epoch")

    stop = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs):
        model.train()
        meter = AverageMeter()
        t0 = time.time()
        for b in loader:
            images = b["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            tokens = b["tokens"].to(device, non_blocking=True)
            cls = b["class_id"].to(device)
            with autocast_ctx(device, amp):
                img, txt, scale = model(images, tokens)
            loss = clip_loss(img, txt, scale, cls, args.alpha)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            meter.update(loss.item(), images.size(0))
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} loss {meter.avg:.4f} scale {scale.item():.1f} "
                      f"lr {opt.param_groups[-1]['lr']:.2e} ({time.time() - t0:.0f} s)", flush=True)
            if budget.exceeded() or (args.max_steps and step >= args.max_steps):
                stop = True
                break

        I, T = embed_split(model, store, "val", device, workers=min(2, args.workers), amp=amp)
        m = retrieval_metrics(I, T)
        print(f"== epoch {epoch} | loss {meter.avg:.4f} | val {m}")
        log.log({"epoch": epoch, "step": step, "loss": meter.avg, "lr": opt.param_groups[-1]["lr"],
                 "scale": model.scale().item(), "elapsed_h": round(budget.elapsed_hours(), 3), **m})
        state = {"model": model.state_dict(), "epoch": epoch, "step": step, "metrics": m, **meta}
        if m["mean_R@1"] > best:
            best = m["mean_R@1"]
            save_checkpoint(state, os.path.join(args.out_dir, "best.pt"))
        save_checkpoint({**state, "opt": opt.state_dict(), "sched": sched.state_dict(),
                         "scaler": scaler.state_dict(), "best": best}, os.path.join(args.out_dir, "last.pt"))
        if stop:
            print("arrêt (budget de temps ou max_steps) : relance avec --init_from pour continuer")
            break

    if (not stop or epoch == args.epochs - 1) and os.path.isfile(os.path.join(args.out_dir, "best.pt")):
        ck = load_checkpoint(os.path.join(args.out_dir, "best.pt"))
        model.load_state_dict(ck["model"])
        I, T = embed_split(model, store, "test", device, workers=min(2, args.workers), amp=amp)
        test_m = retrieval_metrics(I, T)
        print(f"test (espèces jamais vues) : {test_m}")
        save_json({"val_best": ck["metrics"], "test": test_m}, os.path.join(args.out_dir, "metrics.json"))
    log.close()


if __name__ == "__main__":
    main()
