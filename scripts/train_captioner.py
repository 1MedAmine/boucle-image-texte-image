"""Étape 2a : captioner par entropie croisée (teacher forcing). 1 GPU.

    python scripts/train_captioner.py --data_dir /kaggle/input/cub-data --out_dir /kaggle/working/cap_tf --arch transformer
    python scripts/train_captioner.py --data_dir ... --out_dir /kaggle/working/cap_lstm --arch lstm   # baseline
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore, ImageCaptionDataset  # noqa: E402
from cubloop.metrics.captioning import CiderD, corpus_bleu  # noqa: E402
from cubloop.models.captioner import attr_loss, build_captioner, default_captioner_config  # noqa: E402
from cubloop.models.decoding import greedy_decode  # noqa: E402
from cubloop.utils.ckpt import find_resume, load_checkpoint, save_checkpoint  # noqa: E402
from cubloop.utils.misc import (AverageMeter, CSVLogger, TimeBudget, autocast_ctx, make_scaler,  # noqa: E402
                                param_groups, seed_everything, warmup_cosine)


@torch.no_grad()
def evaluate_greedy(model, store, split, device, max_images=600, batch_size=64, amp=True):
    idx = [int(i) for i in store.indices(split) if store.captions[int(i)]][:max_images]
    model.eval()
    hyps, refs = [], []
    for s in range(0, len(idx), batch_size):
        chunk = idx[s:s + batch_size]
        images = torch.stack([store.image_tensor(i) for i in chunk]).to(device)
        with autocast_ctx(device, amp):
            seqs = greedy_decode(model, images, store.max_len)
        for i, seq in zip(chunk, seqs.tolist()):
            hyps.append(store.vocab.decode(seq))
            refs.append(store.captions[i])
    cider, _ = CiderD(refs).compute(hyps, refs)
    bleu = corpus_bleu(hyps, refs)
    return {"CIDEr-D": cider, "BLEU-4": bleu["BLEU-4"]}, hyps[:5]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--arch", choices=["transformer", "lstm"], default="transformer")
    ap.add_argument("--backbone", default="efficientnet_b3")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr_cnn", type=float, default=3e-5)
    ap.add_argument("--freeze_cnn_epochs", type=int, default=2, help="CNN gelé au début, puis fine-tuné")
    ap.add_argument("--weight_decay", type=float, default=0.05)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--attr_weight", type=float, default=0.2, help="poids de la tête auxiliaire d'attributs")
    ap.add_argument("--alpha_c", type=float, default=1.0, help="régularisation doublement stochastique (LSTM)")
    ap.add_argument("--caption_mode", choices=["random", "pairs"], default="pairs")
    ap.add_argument("--patience", type=int, default=6, help="early stopping sur le CIDEr de validation")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--time_budget_hours", type=float, default=11.3)
    ap.add_argument("--init_from", default=None)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--val_images", type=int, default=600)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp
    os.makedirs(args.out_dir, exist_ok=True)
    budget = TimeBudget(args.time_budget_hours)

    store = CUBStore(args.data_dir)
    vocab = store.vocab
    ds = ImageCaptionDataset(store, "train", caption_mode=args.caption_mode, augment=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                        pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    cfg = default_captioner_config(args.arch)
    cfg["backbone"] = args.backbone
    model = build_captioner(len(vocab), store.max_len, cfg, pretrained=not args.no_pretrained).to(device)
    model = model.to(memory_format=torch.channels_last)

    cnn_ids = {id(p) for p in model.cnn_parameters()}
    groups = []
    for g in param_groups(model, args.weight_decay, args.lr):
        cnn = [p for p in g["params"] if id(p) in cnn_ids]
        rest = [p for p in g["params"] if id(p) not in cnn_ids]
        if cnn:
            groups.append({"params": cnn, "weight_decay": g["weight_decay"], "lr": args.lr_cnn, "is_cnn": True})
        if rest:
            groups.append({"params": rest, "weight_decay": g["weight_decay"], "lr": args.lr, "is_cnn": False})
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.98))
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps_per_epoch = max(1, len(loader))
    total = args.epochs * steps_per_epoch
    scaler = make_scaler(device, amp)

    start_epoch, step, best, bad_epochs = 0, 0, -1.0, 0
    resume = find_resume(args.out_dir, args.init_from)
    if resume:
        ck = load_checkpoint(resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best, bad_epochs = ck["epoch"] + 1, ck["step"], ck["best"], ck.get("bad_epochs", 0)
        print(f"reprise depuis {resume} (epoch {start_epoch})")

    meta = {"cfg": cfg, "vocab_size": len(vocab), "max_len": store.max_len, "vocab_fingerprint": vocab.fingerprint(),
            "arch": args.arch}
    log = CSVLogger(os.path.join(args.out_dir, "log.csv"),
                    ["epoch", "step", "loss", "xe", "attr", "val_CIDEr-D", "val_BLEU-4", "elapsed_h"])
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"captioner {args.arch} | {n_params:.1f} M paramètres | {len(ds)} exemples | {steps_per_epoch} it/epoch")

    stop = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs):
        cnn_frozen = epoch < args.freeze_cnn_epochs
        for p in model.cnn_parameters():
            p.requires_grad_(not cnn_frozen)
        model.train()
        m_loss, m_xe, m_attr = AverageMeter(), AverageMeter(), AverageMeter()
        t0 = time.time()
        for b in loader:
            factor = warmup_cosine(step, args.warmup_steps, total, 0.02)
            for g, lr0 in zip(opt.param_groups, base_lrs):
                g["lr"] = lr0 * factor
            images = b["image"].to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
            tokens = b["tokens"].to(device, non_blocking=True)
            tokens_in, targets = tokens[:, :-1], tokens[:, 1:]
            with autocast_ctx(device, amp):
                out = model(images, tokens_in)
            logits = out["logits"].float()
            xe = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=0,
                                 label_smoothing=args.label_smoothing)
            loss = xe
            la = torch.zeros((), device=device)
            if out["attr_logits"] is not None and args.attr_weight > 0:
                la = attr_loss(out["attr_logits"], b["attrs"].to(device), b["attr_w"].to(device))
                loss = loss + args.attr_weight * la
            if "alphas" in out and args.alpha_c > 0:
                valid = targets.ne(0).unsqueeze(-1).float()
                att_sum = (out["alphas"].float() * valid).sum(1)
                loss = loss + args.alpha_c * ((1.0 - att_sum) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 2.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            m_loss.update(loss.item())
            m_xe.update(xe.item())
            m_attr.update(la.item())
            if step % 100 == 0:
                print(f"epoch {epoch} step {step} loss {m_loss.avg:.3f} xe {m_xe.avg:.3f} attr {m_attr.avg:.3f} "
                      f"cnn {'gelé' if cnn_frozen else 'fine-tuné'} ({time.time() - t0:.0f} s)", flush=True)
            if budget.exceeded() or (args.max_steps and step >= args.max_steps):
                stop = True
                break

        metrics, examples = evaluate_greedy(model, store, "val", device, args.val_images, amp=amp)
        print(f"== epoch {epoch} | xe {m_xe.avg:.3f} | val {metrics}")
        for e in examples[:3]:
            print("   ", " ".join(e))
        log.log({"epoch": epoch, "step": step, "loss": m_loss.avg, "xe": m_xe.avg, "attr": m_attr.avg,
                 "val_CIDEr-D": metrics["CIDEr-D"], "val_BLEU-4": metrics["BLEU-4"],
                 "elapsed_h": round(budget.elapsed_hours(), 3)})
        state = {"model": model.state_dict(), "epoch": epoch, "step": step, "metrics": metrics, **meta}
        if metrics["CIDEr-D"] > best:
            best, bad_epochs = metrics["CIDEr-D"], 0
            save_checkpoint(state, os.path.join(args.out_dir, "best.pt"))
        else:
            bad_epochs += 1
        save_checkpoint({**state, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "best": best,
                         "bad_epochs": bad_epochs}, os.path.join(args.out_dir, "last.pt"))
        if stop:
            print("arrêt (budget de temps ou max_steps) : relance avec --init_from pour continuer")
            break
        if bad_epochs >= args.patience:
            print(f"early stopping : pas d'amélioration depuis {args.patience} epochs")
            break
    log.close()
    print(f"meilleur CIDEr-D de validation : {best:.4f} -> {os.path.join(args.out_dir, 'best.pt')}")


if __name__ == "__main__":
    main()
