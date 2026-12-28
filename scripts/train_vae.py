"""Étape 1b : VAE KL-f8 (256 x 256 -> latent 32 x 32 x 4). 1 GPU.

    python scripts/train_vae.py --data_dir /kaggle/input/cub-data --out_dir /kaggle/working/vae --steps 60000

Perte : L1 + LPIPS + 1e-6 x KL, puis à partir de --disc_start un discriminateur PatchGAN (hinge) avec le
poids adaptatif de taming-transformers. Sortie utile pour la suite : vae.pt (poids + facteur d'échelle).
"""

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.utils import save_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from cubloop.data.datasets import CUBStore, ImageDataset  # noqa: E402
from cubloop.models.common import u8_to_pm1  # noqa: E402
from cubloop.models.vae import AutoencoderKL, NLayerDiscriminator, kl_loss  # noqa: E402
from cubloop.utils.ckpt import find_resume, load_checkpoint, save_checkpoint  # noqa: E402
from cubloop.utils.misc import (AverageMeter, CSVLogger, TimeBudget, autocast_ctx, infinite_loader,  # noqa: E402
                                make_scaler, save_json, seed_everything)


def build_lpips(device, enabled):
    if not enabled:
        return None
    try:
        import lpips
    except ImportError as e:
        raise RuntimeError("pip install lpips (ou --perceptual_weight 0 pour un test hors ligne)") from e
    net = lpips.LPIPS(net="vgg", verbose=False).to(device).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def adaptive_weight(rec_loss, g_loss, last_layer, scaler):
    """||grad rec|| / ||grad GAN|| sur la dernière couche du décodeur (Esser et al., taming-transformers)."""
    s = min(scaler.get_scale(), 1024.0) if scaler.is_enabled() else 1.0
    g_rec = torch.autograd.grad(rec_loss * s, last_layer, retain_graph=True)[0]
    g_gan = torch.autograd.grad(g_loss * s, last_layer, retain_graph=True)[0]
    w = g_rec.float().norm() / (g_gan.float().norm() + 1e-4 * s)
    if not torch.isfinite(w):
        return torch.zeros((), device=rec_loss.device)
    return w.clamp(0.0, 1e4).detach()


@torch.no_grad()
def compute_scale_factor(vae, store, device, n=2000, batch_size=32, amp=True):
    """Comme Stable Diffusion : on normalise les latents pour qu'ils aient un écart-type proche de 1."""
    idx = store.indices("train")[:n]
    zs = []
    for s in range(0, len(idx), batch_size):
        x = torch.stack([store.image_tensor(int(i)) for i in idx[s:s + batch_size]]).to(device)
        with autocast_ctx(device, amp):
            mean, logvar = vae.encode(u8_to_pm1(x))
        z = mean.float() + torch.exp(0.5 * logvar.float()) * torch.randn_like(mean.float())
        zs.append(z.cpu())
    z = torch.cat(zs)
    return float(1.0 / z.flatten().std().item()), float(z.mean().item())


@torch.no_grad()
def evaluate(vae, lp, x_val, device, amp=True):
    with autocast_ctx(device, amp):
        rec, _, _ = vae(x_val, sample=False)
    rec = rec.float().clamp(-1, 1)
    mse = ((rec - x_val) / 2).pow(2).flatten(1).mean(1)
    psnr = (10 * torch.log10(1.0 / mse.clamp(min=1e-10))).mean().item()
    lp_val = lp(x_val, rec).mean().item() if lp is not None else float("nan")
    return {"psnr": psnr, "lpips": lp_val}, rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--steps", type=int, default=50000)
    ap.add_argument("--batch_size", type=int, default=16, help="batch pendant la phase en crops")
    ap.add_argument("--full_res_steps", type=int, default=8000, help="dernières itérations en 256 x 256 entières")
    ap.add_argument("--batch_size_full", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--ch", type=int, default=64, help="largeur de base (128 = qualité proche du VAE de SD, plus lent)")
    ap.add_argument("--crop", type=int, default=128,
                    help="taille des crops de la 1re phase (le VAE est convolutif : 4x moins de calcul qu'en 256)")
    ap.add_argument("--kl_weight", type=float, default=1e-6)
    ap.add_argument("--perceptual_weight", type=float, default=1.0)
    ap.add_argument("--disc_weight", type=float, default=0.5)
    ap.add_argument("--disc_start", type=int, default=15000)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--ckpt_every_min", type=float, default=30.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_amp", action="store_true")
    ap.add_argument("--time_budget_hours", type=float, default=11.3)
    ap.add_argument("--init_from", default=None)
    args = ap.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = not args.no_amp
    os.makedirs(os.path.join(args.out_dir, "samples"), exist_ok=True)
    budget = TimeBudget(args.time_budget_hours)
    store = CUBStore(args.data_dir)

    def make_iter(full_res):
        crop = None if (full_res or args.crop >= store.image_size) else args.crop
        ds_ = ImageDataset(store, "train", augment=True, crop=crop)
        bs = args.batch_size_full if full_res else args.batch_size
        loader_ = DataLoader(ds_, batch_size=bs, shuffle=True, num_workers=args.workers, drop_last=True,
                             pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
        return infinite_loader(loader_), len(ds_)
    val_idx = store.indices("val")[:16]
    x_val = u8_to_pm1(torch.stack([store.image_tensor(int(i)) for i in val_idx])).to(device)

    vae = AutoencoderKL({"ch": args.ch}).to(device)
    disc = NLayerDiscriminator().to(device)
    lp = build_lpips(device, args.perceptual_weight > 0)
    opt_ae = torch.optim.Adam(vae.parameters(), lr=args.lr, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.9))
    scaler_ae, scaler_d = make_scaler(device, amp), make_scaler(device, amp)

    step = 0
    resume = find_resume(args.out_dir, args.init_from)
    if resume:
        ck = load_checkpoint(resume)
        vae.load_state_dict(ck["model"])
        disc.load_state_dict(ck["disc"])
        opt_ae.load_state_dict(ck["opt_ae"])
        opt_d.load_state_dict(ck["opt_d"])
        scaler_ae.load_state_dict(ck["scaler_ae"])
        scaler_d.load_state_dict(ck["scaler_d"])
        step = ck["step"]
        print(f"reprise depuis {resume} (step {step})")

    n_params = sum(p.numel() for p in vae.parameters()) / 1e6
    switch_step = max(0, args.steps - args.full_res_steps)
    print(f"VAE {n_params:.1f} M paramètres | facteur {vae.downsample_factor} | crops {args.crop} puis 256 "
          f"à partir de {switch_step} | discriminateur à partir de {args.disc_start}")
    log = CSVLogger(os.path.join(args.out_dir, "log.csv"),
                    ["step", "rec", "l1", "lpips", "kl", "g", "d", "d_weight", "val_psnr", "val_lpips", "it_s"])
    meters = {k: AverageMeter() for k in ("rec", "l1", "lpips", "kl", "g", "d", "d_weight")}

    def save_all(final=False):
        sf = None
        if final:
            sf, zmean = compute_scale_factor(vae, store, device, amp=amp)
            print(f"facteur d'échelle des latents : {sf:.5f} (moyenne {zmean:.4f})")
            save_checkpoint({"model": vae.state_dict(), "cfg": vae.cfg, "scale_factor": sf, "step": step},
                            os.path.join(args.out_dir, "vae.pt"))
        save_checkpoint({"model": vae.state_dict(), "disc": disc.state_dict(), "opt_ae": opt_ae.state_dict(),
                         "opt_d": opt_d.state_dict(), "scaler_ae": scaler_ae.state_dict(),
                         "scaler_d": scaler_d.state_dict(), "step": step, "cfg": vae.cfg},
                        os.path.join(args.out_dir, "last.pt"))
        return sf

    last_ckpt = time.time()
    t0, s0 = time.time(), step
    phase_full = step >= switch_step
    it, n_train = make_iter(phase_full)
    vae.train()
    disc.train()
    while step < args.steps:
        if not phase_full and step >= switch_step:
            phase_full = True
            it, _ = make_iter(True)
            print(f"step {step} : passage aux images entières 256 x 256 (batch {args.batch_size_full})")
        x = u8_to_pm1(next(it)["image"].to(device, non_blocking=True))
        use_disc = step >= args.disc_start
        disc.requires_grad_(False)
        with autocast_ctx(device, amp):
            rec, mean, logvar = vae(x)
            l1 = (x - rec).abs().mean()
            lpl = lp(x, rec).mean() if lp is not None else torch.zeros((), device=device)
            rec_loss = l1 + args.perceptual_weight * lpl
            kl = kl_loss(mean, logvar)
            g_loss = -disc(rec).mean() if use_disc else torch.zeros((), device=device)
        d_weight = adaptive_weight(rec_loss, g_loss, vae.last_layer(), scaler_ae) * args.disc_weight \
            if use_disc else torch.zeros((), device=device)
        loss = rec_loss + args.kl_weight * kl + d_weight * g_loss
        opt_ae.zero_grad(set_to_none=True)
        scaler_ae.scale(loss).backward()
        scaler_ae.unscale_(opt_ae)
        torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
        scaler_ae.step(opt_ae)
        scaler_ae.update()

        d_loss = torch.zeros((), device=device)
        if use_disc:
            disc.requires_grad_(True)
            with autocast_ctx(device, amp):
                logits_real = disc(x)
                logits_fake = disc(rec.detach())
                d_loss = 0.5 * (F.relu(1.0 - logits_real).mean() + F.relu(1.0 + logits_fake).mean())
            opt_d.zero_grad(set_to_none=True)
            scaler_d.scale(d_loss).backward()
            scaler_d.step(opt_d)
            scaler_d.update()
        step += 1
        for k, v in (("rec", rec_loss), ("l1", l1), ("lpips", lpl), ("kl", kl), ("g", g_loss), ("d", d_loss),
                     ("d_weight", d_weight)):
            meters[k].update(float(v.detach()))

        if step % 100 == 0:
            speed = (step - s0) / max(1e-6, time.time() - t0)
            print(f"step {step} rec {meters['rec'].avg:.4f} (l1 {meters['l1'].avg:.4f}, lpips {meters['lpips'].avg:.4f}) "
                  f"kl {meters['kl'].avg:.1f} g {meters['g'].avg:.3f} d {meters['d'].avg:.3f} "
                  f"w {meters['d_weight'].avg:.3f} | {speed:.2f} it/s", flush=True)
        if step % args.eval_every == 0 or step == args.steps:
            vae.eval()
            m, rec_val = evaluate(vae, lp, x_val, device, amp)
            vae.train()
            save_image(torch.cat([x_val[:8], rec_val[:8]]) * 0.5 + 0.5,
                       os.path.join(args.out_dir, "samples", f"rec_{step:07d}.png"), nrow=8)
            speed = (step - s0) / max(1e-6, time.time() - t0)
            print(f"== step {step} | val PSNR {m['psnr']:.2f} dB | LPIPS {m['lpips']:.4f}")
            log.log({"step": step, **{k: v.avg for k, v in meters.items()}, "val_psnr": m["psnr"],
                     "val_lpips": m["lpips"], "it_s": round(speed, 3)})
            for v in meters.values():
                v.reset()
        if (time.time() - last_ckpt) / 60.0 > args.ckpt_every_min:
            save_all()
            last_ckpt = time.time()
        if budget.exceeded():
            print("budget de temps atteint : sauvegarde. Relance avec --init_from pour continuer.")
            break

    vae.eval()
    sf = save_all(final=True)
    m, _ = evaluate(vae, lp, x_val, device, amp)
    save_json({"step": step, "scale_factor": sf, **m}, os.path.join(args.out_dir, "metrics.json"))
    print(f"terminé : {os.path.join(args.out_dir, 'vae.pt')}")


if __name__ == "__main__":
    main()
