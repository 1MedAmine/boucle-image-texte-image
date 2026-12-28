"""Étape 3 : U-Net de diffusion latente conditionné par le texte. Les 2 T4 avec torchrun (DDP).

    torchrun --nproc_per_node=2 scripts/train_ldm.py --data_dir /kaggle/input/cub-data \
        --latents /kaggle/input/latents/latents.pt --clip_ckpt /kaggle/input/clip-main/best.pt \
        --vae_ckpt /kaggle/input/vae/vae.pt --out_dir /kaggle/working/ldm --steps 200000

Session suivante : ajoute la sortie précédente en input et passe
--init_from /kaggle/input/<sortie-precedente>/ldm/last.pt. L'entraînement s'arrête seul avant 12 h.
"""

import argparse
import json
import os
import sys
import time

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore, LatentCaptionDataset  # noqa: E402
from cubloop.diffusion import GaussianDiffusion, make_guided_eps_fn  # noqa: E402
from cubloop.models.clip_cub import load_clip  # noqa: E402
from cubloop.models.conditioning import TextConditioner, drop_condition  # noqa: E402
from cubloop.models.unet import UNet, default_unet_config  # noqa: E402
from cubloop.models.vae import load_vae  # noqa: E402
from cubloop.utils.ckpt import find_resume, load_checkpoint, save_checkpoint  # noqa: E402
from cubloop.utils.dist import (all_reduce_mean, broadcast_flag, check_communication, cleanup,  # noqa: E402
                                init_distributed, is_main, print0, unwrap)
from cubloop.utils.ema import EMA  # noqa: E402
from cubloop.utils.misc import (CSVLogger, TimeBudget, autocast_ctx, infinite_loader, make_scaler,  # noqa: E402
                                seed_everything, warmup_constant)


@torch.no_grad()
def preview(ema_unet, diffusion, conditioner, vae, store, tokens, device, scale_factor, guidance, steps, path, amp):
    cond = conditioner(tokens)
    uncond = conditioner.null(tokens.size(0), store.max_len, device)
    eps_fn = make_guided_eps_fn(ema_unet, cond, uncond, guidance, lambda: autocast_ctx(device, amp))
    C, S = ema_unet.cfg["in_ch"], ema_unet.cfg["latent_size"]
    g = torch.Generator(device=device).manual_seed(0)
    z = diffusion.sample(eps_fn, (tokens.size(0), C, S, S), steps=steps, generator=g, device=device)
    with autocast_ctx(device, amp):
        x = vae.decode(z / scale_factor).float().clamp(-1, 1)
    save_image(x * 0.5 + 0.5, path, nrow=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--latents", required=True)
    ap.add_argument("--clip_ckpt", required=True)
    ap.add_argument("--vae_ckpt", default=None, help="seulement pour les aperçus pendant l'entraînement")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--batch_size", type=int, default=32, help="par GPU")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=1000)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--ema_decay", type=float, default=0.9999)
    ap.add_argument("--cond_drop", type=float, default=0.1, help="probabilité de retirer le texte (CFG)")
    ap.add_argument("--min_snr_gamma", type=float, default=5.0, help="0 = perte MSE standard")
    ap.add_argument("--schedule", default="scaled_linear", choices=["scaled_linear", "linear", "cosine"])
    ap.add_argument("--T", type=int, default=1000)
    ap.add_argument("--base", type=int, default=128, help="largeur du U-Net (96 plus rapide, 160 plus gros)")
    ap.add_argument("--grad_ckpt", action="store_true", help="économise la mémoire, ~25 %% plus lent")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--time_budget_hours", type=float, default=11.3)
    ap.add_argument("--init_from", default=None)
    ap.add_argument("--sample_every", type=int, default=5000)
    ap.add_argument("--sample_guidance", type=float, default=4.0)
    ap.add_argument("--sample_steps", type=int, default=25)
    ap.add_argument("--ckpt_every_min", type=float, default=30.0)
    ap.add_argument("--snapshot_every", type=int, default=25000,
                    help="garde aussi les poids EMA tous les N pas (pour choisir le meilleur par FID)")
    ap.add_argument("--log_every", type=int, default=100)
    args = ap.parse_args()

    rank, world, local_rank, device = init_distributed()
    print0(f"communication entre GPU OK ({check_communication(device)} processus)")
    seed_everything(args.seed + rank)
    amp = not args.no_amp
    if is_main():
        os.makedirs(os.path.join(args.out_dir, "samples"), exist_ok=True)
    budget = TimeBudget(args.time_budget_hours)

    store = CUBStore(args.data_dir, in_memory=False)
    latents = torch.load(args.latents, map_location="cpu", weights_only=False)
    if latents.get("vocab_fingerprint") and latents["vocab_fingerprint"] != store.vocab.fingerprint():
        raise ValueError("les latents n'ont pas été calculés avec ce cache de données")
    scale_factor = float(latents["scale_factor"])
    ds = LatentCaptionDataset(store, latents, "train")
    sampler = DistributedSampler(ds, shuffle=True, drop_last=True) if world > 1 else None
    loader = DataLoader(ds, batch_size=args.batch_size, sampler=sampler, shuffle=sampler is None,
                        num_workers=args.workers, drop_last=True, pin_memory=device.type == "cuda",
                        persistent_workers=args.workers > 0)

    clip = load_clip(args.clip_ckpt, device)
    if clip.vocab_fingerprint != store.vocab.fingerprint():
        raise ValueError("CLIP-CUB n'a pas été entraîné avec ce vocabulaire")
    conditioner = TextConditioner(clip).to(device)
    null = conditioner.null(args.batch_size, store.max_len, device)

    C, S = latents["mean"].shape[2], latents["mean"].shape[-1]
    unet_cfg = default_unet_config()
    unet_cfg.update({"in_ch": C, "latent_size": S, "base": args.base, "ctx_dim": clip.text_encoder.out_dim,
                     "pooled_dim": clip.cfg["embed_dim"]})
    unet = UNet(unet_cfg, grad_checkpointing=args.grad_ckpt).to(device)
    ema = EMA(unet, decay=args.ema_decay) if is_main() else None
    opt = torch.optim.AdamW(unet.parameters(), lr=args.lr, betas=(0.9, 0.999), weight_decay=args.weight_decay)
    scaler = make_scaler(device, amp)
    diffusion = GaussianDiffusion(args.T, args.schedule, device)

    step = 0
    resume = find_resume(args.out_dir, args.init_from)
    if resume:
        ck = load_checkpoint(resume)
        unet.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        step = ck["step"]
        if ema is not None:
            ema.load_state_dict(ck["ema"])
        print0(f"reprise depuis {resume} (step {step})")
    model = DDP(unet, device_ids=[local_rank] if device.type == "cuda" else None) if world > 1 else unet
    if world > 1 and device.type == "cuda":
        # gradients échangés en fp16 : deux fois moins de trafic entre les T4 (liés en PCIe, sans NVLink)
        from torch.distributed.algorithms.ddp_comm_hooks import default_hooks
        model.register_comm_hook(state=None, hook=default_hooks.fp16_compress_hook)

    vae, preview_tokens = None, None
    if is_main():
        if args.vae_ckpt:
            vae = load_vae(args.vae_ckpt, device)
        val_idx = store.indices("val")[:8]
        preview_tokens = torch.stack([store.encode_caption(store.captions[int(i)][0]) for i in val_idx]).to(device)
        with open(os.path.join(args.out_dir, "samples", "captions.txt"), "w") as f:
            for i in val_idx:
                f.write(" ".join(store.captions[int(i)][0]) + "\n")
    n_params = sum(p.numel() for p in unet.parameters()) / 1e6
    print0(f"U-Net {n_params:.1f} M paramètres | latents {C}x{S}x{S} | {len(ds)} images | "
           f"batch global {args.batch_size * world} | {world} GPU | schedule {args.schedule} | Min-SNR {args.min_snr_gamma}")
    log = CSVLogger(os.path.join(args.out_dir, "log.csv"), ["step", "loss", "lr", "it_s", "elapsed_h"]) \
        if is_main() else None

    def save(path_name="last.pt"):
        state = {"model": unwrap(model).state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
                 "scaler": scaler.state_dict(), "step": step, "unet_cfg": unet_cfg, "scale_factor": scale_factor,
                 "schedule": args.schedule, "T": args.T, "vocab_fingerprint": store.vocab.fingerprint(),
                 "max_len": store.max_len}
        save_checkpoint(state, os.path.join(args.out_dir, path_name))
        light = {k: state[k] for k in ("ema", "step", "unet_cfg", "scale_factor", "schedule", "T",
                                       "vocab_fingerprint", "max_len")}
        light["model"] = None
        save_checkpoint(light, os.path.join(args.out_dir, "ldm_ema.pt"))
        with open(os.path.join(args.out_dir, "progress.json"), "w") as f:
            json.dump({"step": step, "steps_target": args.steps, "elapsed_h_this_session": round(budget.elapsed_hours(), 2)}, f)

    loss_acc, loss_n = torch.zeros((), device=device), 0
    it = infinite_loader(loader, sampler)
    last_ckpt, t0, s0 = time.time(), time.time(), step
    model.train()
    while step < args.steps:
        b = next(it)
        mean = b["mean"].to(device, non_blocking=True)
        logvar = b["logvar"].to(device, non_blocking=True)
        z0 = (mean + torch.exp(0.5 * logvar) * torch.randn_like(mean)) * scale_factor
        with autocast_ctx(device, amp):
            cond = conditioner(b["tokens"].to(device, non_blocking=True))
        cond = drop_condition(cond, null, args.cond_drop)
        t = torch.randint(0, args.T, (z0.size(0),), device=device)
        noise = torch.randn_like(z0)
        zt = diffusion.q_sample(z0, t, noise)
        lr = args.lr * warmup_constant(step, args.warmup_steps)
        for g in opt.param_groups:
            g["lr"] = lr
        with autocast_ctx(device, amp):
            eps = model(zt, t, cond["ctx"], cond["mask"], cond["pooled"])
        loss = diffusion.training_loss(eps, noise, t, args.min_snr_gamma)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(unet.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        if ema is not None:
            ema.update(unwrap(model), step)
        loss_acc += loss.detach()   # pas de .item() à chaque pas : on évite de synchroniser le GPU
        loss_n += 1

        if step % args.log_every == 0:
            avg = all_reduce_mean((loss_acc / max(1, loss_n)).item(), device)
            speed = (step - s0) / max(1e-6, time.time() - t0)
            eta = (args.steps - step) / max(1e-6, speed) / 3600
            print0(f"step {step} loss {avg:.4f} lr {lr:.2e} | {speed:.2f} it/s | reste ~{eta:.1f} h", flush=True)
            if log is not None:
                log.log({"step": step, "loss": avg, "lr": lr, "it_s": round(speed, 3),
                         "elapsed_h": round(budget.elapsed_hours(), 3)})
            loss_acc.zero_()
            loss_n = 0
        if is_main() and args.snapshot_every and step % args.snapshot_every == 0:
            save_checkpoint({"ema": ema.state_dict(), "model": None, "step": step, "unet_cfg": unet_cfg,
                             "scale_factor": scale_factor, "schedule": args.schedule, "T": args.T,
                             "vocab_fingerprint": store.vocab.fingerprint(), "max_len": store.max_len},
                            os.path.join(args.out_dir, f"ldm_ema_step{step:07d}.pt"))
        if is_main() and vae is not None and (step % args.sample_every == 0 or step == 1):
            preview(ema.model, diffusion, conditioner, vae, store, preview_tokens, device, scale_factor,
                    args.sample_guidance, args.sample_steps, os.path.join(args.out_dir, "samples", f"step_{step:07d}.png"),
                    amp)
        if step % 25 == 0:   # vérifications de temps groupées (chaque vérification synchronise les 2 GPU)
            want_ckpt = (time.time() - last_ckpt) / 60.0 > args.ckpt_every_min
            if broadcast_flag(want_ckpt, device):
                if is_main():
                    save()
                last_ckpt = time.time()
            if broadcast_flag(budget.exceeded(), device):
                print0("budget de temps atteint : sauvegarde. Relance avec --init_from pour continuer.")
                break

    if is_main():
        save()
        print0(f"sauvegardé : {os.path.join(args.out_dir, 'last.pt')} et ldm_ema.pt (step {step})")
    cleanup()


if __name__ == "__main__":
    main()
