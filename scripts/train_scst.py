"""Étape 2b : SCST (self-critical sequence training) à partir du captioner entraîné par entropie croisée.

Récompense = CIDEr-D(description échantillonnée, 10 références) + lambda x sim_CLIP-CUB(image, description).
Baseline = moyenne des récompenses des autres échantillons de la même image (variante « new SCST »).

    python scripts/train_scst.py --data_dir /kaggle/input/cub-data --init_ckpt /kaggle/input/cap-tf/best.pt \
        --clip_ckpt /kaggle/input/clip-main/best.pt --clip_weight 5 --out_dir /kaggle/working/cap_scst
Ablation : --clip_weight 0 donne le SCST classique (CIDEr seul).
"""

import argparse
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore, ImageDataset  # noqa: E402
from cubloop.metrics.captioning import CiderD, corpus_bleu  # noqa: E402
from cubloop.models.captioner import load_captioner  # noqa: E402
from cubloop.models.clip_cub import load_clip  # noqa: E402
from cubloop.models.decoding import greedy_decode, sample_decode, seqs_to_tokens_in, to_clip_tokens  # noqa: E402
from cubloop.utils.ckpt import find_resume, load_checkpoint, save_checkpoint  # noqa: E402
from cubloop.utils.misc import AverageMeter, CSVLogger, TimeBudget, autocast_ctx, make_scaler, seed_everything  # noqa: E402


@torch.no_grad()
def evaluate(model, store, device, clip=None, max_images=600, batch_size=64, amp=True):
    idx = [int(i) for i in store.indices("val") if store.captions[int(i)]][:max_images]
    hyps, refs, sims = [], [], []
    for s in range(0, len(idx), batch_size):
        chunk = idx[s:s + batch_size]
        images = torch.stack([store.image_tensor(i) for i in chunk]).to(device)
        with autocast_ctx(device, amp):
            seqs = greedy_decode(model, images, store.max_len)
            if clip is not None:
                sim = (clip.encode_image(images) * clip.encode_text(to_clip_tokens(seqs, store.max_len))).sum(-1)
                sims.extend(sim.float().tolist())
        for i, seq in zip(chunk, seqs.tolist()):
            hyps.append(store.vocab.decode(seq))
            refs.append(store.captions[i])
    out = {"CIDEr-D": CiderD(refs).compute(hyps, refs)[0], "BLEU-4": corpus_bleu(hyps, refs)["BLEU-4"]}
    if sims:
        out["clip_sim"] = float(np.mean(sims))
    return out, hyps[:4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--init_ckpt", required=True, help="best.pt du captioner entraîné par entropie croisée")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--clip_ckpt", default=None, help="CLIP-CUB (variant main) pour le terme de récompense")
    ap.add_argument("--clip_weight", type=float, default=5.0)
    ap.add_argument("--n_samples", type=int, default=5)
    ap.add_argument("--batch_size", type=int, default=32, help="images par lot (x n_samples descriptions)")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--train_cnn", action="store_true", help="par défaut le CNN reste gelé pendant le SCST")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--time_budget_hours", type=float, default=11.3)
    ap.add_argument("--init_from", default=None, help="reprendre un SCST interrompu")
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

    base_ck = load_checkpoint(args.init_ckpt)
    model = load_captioner(args.init_ckpt, device)
    assert base_ck.get("vocab_fingerprint") == vocab.fingerprint(), "vocabulaire différent entre données et captioner"
    model.eval()   # dropout coupé : même distribution pour l'échantillonnage et le gradient
    for p in model.cnn_parameters():
        p.requires_grad_(args.train_cnn)

    clip = None
    if args.clip_ckpt and args.clip_weight > 0:
        clip = load_clip(args.clip_ckpt, device)
        assert clip.vocab_fingerprint == vocab.fingerprint(), "vocabulaire différent entre CLIP-CUB et captioner"
        for p in clip.parameters():
            p.requires_grad_(False)

    train_idx = [int(i) for i in store.indices("train") if store.captions[int(i)]]
    cider = CiderD([store.captions[i] for i in train_idx])   # df calculées sur les références du train
    ref_cache = {}

    def refs_of(i):
        if i not in ref_cache:
            ref_cache[i] = cider.prepare_refs(store.captions[i])
        return ref_cache[i]

    ds = ImageDataset(store, "train", augment=False, indices=train_idx)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=args.workers, drop_last=True,
                        persistent_workers=args.workers > 0)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    scaler = make_scaler(device, amp)

    start_epoch, step, best = 0, 0, -1.0
    resume = find_resume(args.out_dir, args.init_from)
    if resume:
        ck = load_checkpoint(resume)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, step, best = ck["epoch"] + 1, ck["step"], ck["best"]
        print(f"reprise depuis {resume} (epoch {start_epoch})")
    else:
        m0, _ = evaluate(model, store, device, clip, args.val_images, amp=amp)
        print(f"avant SCST (val) : {m0}")
        best = m0["CIDEr-D"]
        save_checkpoint({k: v for k, v in base_ck.items() if k in ("model", "cfg", "vocab_size", "max_len",
                                                                    "vocab_fingerprint", "arch")} |
                        {"metrics": m0, "epoch": -1, "step": 0, "scst": True}, os.path.join(args.out_dir, "best.pt"))

    meta = {k: base_ck[k] for k in ("cfg", "vocab_size", "max_len", "vocab_fingerprint", "arch") if k in base_ck}
    meta["scst"] = {"clip_weight": args.clip_weight if clip is not None else 0.0, "n_samples": args.n_samples}
    log = CSVLogger(os.path.join(args.out_dir, "log.csv"),
                    ["epoch", "step", "reward", "cider", "clip_sim", "cider_std", "clip_std", "loss",
                     "val_CIDEr-D", "val_BLEU-4", "val_clip_sim", "elapsed_h"])
    n = args.n_samples
    stop = False
    epoch = start_epoch - 1
    for epoch in range(start_epoch, args.epochs):
        meters = {k: AverageMeter() for k in ("reward", "cider", "clip_sim", "cider_std", "clip_std", "loss")}
        t0 = time.time()
        for b in loader:
            images = b["image"].to(device, non_blocking=True)
            idx = b["index"].tolist()
            B = images.size(0)
            with torch.no_grad(), autocast_ctx(device, amp):
                feats = model.cnn_features(images) if not args.train_cnn else None
                enc_ng = model.encode(images, cnn_feats=feats)
                samples = sample_decode(model, enc_ng, n, store.max_len, temperature=args.temperature)
            # récompenses
            hyps = [vocab.decode(s) for s in samples.tolist()]
            r_cider = np.array([cider.score(h, refs_of(idx[k // n])) for k, h in enumerate(hyps)], dtype=np.float32)
            reward = torch.from_numpy(r_cider).to(device)
            r_clip = torch.zeros_like(reward)
            if clip is not None:
                with torch.no_grad(), autocast_ctx(device, amp):
                    img_emb = clip.encode_image(images).repeat_interleave(n, 0)
                    txt_emb = clip.encode_text(to_clip_tokens(samples, store.max_len))
                    r_clip = (img_emb * txt_emb).sum(-1).float()
                reward = reward + args.clip_weight * r_clip
            R = reward.view(B, n)
            baseline = (R.sum(1, keepdim=True) - R) / max(1, n - 1)
            adv = (R - baseline).view(-1).detach()
            # gradient de la politique : recalcul des log-probas des mots échantillonnés
            tokens_in, mask = seqs_to_tokens_in(samples)
            with autocast_ctx(device, amp):
                feats_g = feats if not args.train_cnn else None
                enc = model.expand_enc(model.encode(images, cnn_feats=feats_g), n)
                logits = model.forward_from_enc(enc, tokens_in)
            logp = F.log_softmax(logits.float(), dim=-1).gather(-1, samples.unsqueeze(-1)).squeeze(-1)
            maskf = mask.float()
            loss = -(adv.unsqueeze(1) * logp * maskf).sum() / maskf.sum().clamp(min=1)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            meters["reward"].update(reward.mean().item())
            meters["cider"].update(float(r_cider.mean()))
            meters["clip_sim"].update(r_clip.mean().item())
            meters["cider_std"].update(float(r_cider.reshape(B, n).std(1).mean()))
            meters["clip_std"].update(r_clip.view(B, n).std(1).mean().item())
            meters["loss"].update(loss.item())
            if step % 50 == 0:
                print(f"epoch {epoch} step {step} reward {meters['reward'].avg:.3f} cider {meters['cider'].avg:.3f} "
                      f"clip {meters['clip_sim'].avg:.3f} (écarts-types cider {meters['cider_std'].avg:.3f} / "
                      f"clip {meters['clip_std'].avg:.4f}) ({time.time() - t0:.0f} s)", flush=True)
            if budget.exceeded() or (args.max_steps and step >= args.max_steps):
                stop = True
                break

        m, ex = evaluate(model, store, device, clip, args.val_images, amp=amp)
        print(f"== epoch {epoch} | val {m}")
        for e in ex[:3]:
            print("   ", " ".join(e))
        log.log({"epoch": epoch, "step": step, **{k: v.avg for k, v in meters.items()},
                 "val_CIDEr-D": m["CIDEr-D"], "val_BLEU-4": m["BLEU-4"], "val_clip_sim": m.get("clip_sim", ""),
                 "elapsed_h": round(budget.elapsed_hours(), 3)})
        state = {"model": model.state_dict(), "epoch": epoch, "step": step, "metrics": m, **meta}
        if m["CIDEr-D"] > best:
            best = m["CIDEr-D"]
            save_checkpoint(state, os.path.join(args.out_dir, "best.pt"))
        save_checkpoint({**state, "opt": opt.state_dict(), "scaler": scaler.state_dict(), "best": best},
                        os.path.join(args.out_dir, "last.pt"))
        if stop:
            print("arrêt (budget de temps ou max_steps) : relance avec --init_from pour continuer")
            break
    log.close()
    print(f"meilleur CIDEr-D de validation : {best:.4f}")


if __name__ == "__main__":
    main()
