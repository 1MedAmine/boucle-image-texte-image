"""Vérifie la demi-précision (comme sur le T4) sans GPU : tous les scripts tournent sous autocast float16 sur CPU.

Les erreurs de types (float16 mélangé à float32 dans une opération qui ne le supporte pas) apparaîtraient ici
au lieu d'apparaître sur Kaggle.

    python tests/amp_check.py --data_dir /tmp/cub_data --work /tmp/amp_check
"""

import argparse
import os
import runpy
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import cubloop.utils.misc as M  # noqa: E402

M.autocast_ctx = lambda device, enabled=True: torch.autocast("cpu", dtype=torch.float16, enabled=enabled)


def run(script, *args):
    t0 = time.time()
    sys.argv = [script] + [str(a) for a in args]
    runpy.run_path(os.path.join(ROOT, "scripts", script), run_name="__main__")
    print(f"[AMP OK] {script} ({time.time() - t0:.0f} s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--work", default="/tmp/amp_check")
    a = ap.parse_args()
    D, W = a.data_dir, a.work
    C = ["--workers", 0, "--no_pretrained"]
    run("train_clip.py", "--data_dir", D, "--out_dir", f"{W}/clip_main", "--epochs", 1, "--batch_size", 16, *C)
    run("train_clip.py", "--data_dir", D, "--out_dir", f"{W}/clip_judge", "--variant", "judge", "--epochs", 1,
        "--batch_size", 16, "--max_steps", 3, *C)
    run("train_attr_classifier.py", "--data_dir", D, "--out_dir", f"{W}/attr", "--epochs", 1, "--batch_size", 16, *C)
    run("train_captioner.py", "--data_dir", D, "--out_dir", f"{W}/cap_tf", "--arch", "transformer", "--epochs", 1,
        "--batch_size", 8, "--backbone", "efficientnet_b0", "--max_steps", 4, "--val_images", 8, *C)
    run("train_captioner.py", "--data_dir", D, "--out_dir", f"{W}/cap_lstm", "--arch", "lstm", "--epochs", 1,
        "--batch_size", 8, "--backbone", "efficientnet_b0", "--max_steps", 4, "--val_images", 8, *C)
    run("train_scst.py", "--data_dir", D, "--init_ckpt", f"{W}/cap_tf/best.pt", "--clip_ckpt", f"{W}/clip_main/best.pt",
        "--out_dir", f"{W}/scst", "--epochs", 1, "--batch_size", 4, "--n_samples", 3, "--max_steps", 3,
        "--workers", 0, "--val_images", 8)
    run("train_vae.py", "--data_dir", D, "--out_dir", f"{W}/vae", "--steps", 12, "--batch_size", 2, "--crop", 64,
        "--full_res_steps", 4, "--batch_size_full", 1, "--ch", 32, "--disc_start", 6, "--eval_every", 6,
        "--perceptual_weight", 0, "--workers", 0)
    run("cache_latents.py", "--data_dir", D, "--vae_ckpt", f"{W}/vae/vae.pt", "--out", f"{W}/latents/latents.pt",
        "--batch_size", 8)
    run("train_ldm.py", "--data_dir", D, "--latents", f"{W}/latents/latents.pt", "--clip_ckpt",
        f"{W}/clip_main/best.pt", "--vae_ckpt", f"{W}/vae/vae.pt", "--out_dir", f"{W}/ldm", "--steps", 6,
        "--batch_size", 4, "--base", 32, "--workers", 0, "--sample_every", 3, "--sample_steps", 3, "--log_every", 3,
        "--snapshot_every", 0)
    run("eval_captioner.py", "--data_dir", D, "--ckpts", f"tf={W}/scst/best.pt,lstm={W}/cap_lstm/best.pt",
        "--clip_ckpt", f"{W}/clip_main/best.pt", "--out_dir", f"{W}/eval_cap", "--max_images", 8, "--batch_size", 4,
        "--beam", 3)
    run("eval_generator.py", "--data_dir", D, "--ldm_ckpt", f"{W}/ldm/ldm_ema.pt", "--vae_ckpt", f"{W}/vae/vae.pt",
        "--clip_ckpt", f"{W}/clip_main/best.pt", "--judge_ckpt", f"{W}/clip_judge/best.pt", "--guidance", "1,4",
        "--num_images", 8, "--batch_size", 4, "--steps", 3, "--no_fid", "--out_dir", f"{W}/eval_gen")
    run("run_loop.py", "--data_dir", D, "--captioner_ckpt", f"{W}/scst/best.pt", "--clip_ckpt",
        f"{W}/clip_main/best.pt", "--ldm_ckpt", f"{W}/ldm/ldm_ema.pt", "--vae_ckpt", f"{W}/vae/vae.pt",
        "--judge_ckpt", f"{W}/clip_judge/best.pt", "--attr_ckpt", f"{W}/attr/best.pt", "--out_dir", f"{W}/loop",
        "--max_images", 4, "--batch_size", 2, "--n_gen", 2, "--steps", 3, "--beam", 2)
    print("TOUS LES SCRIPTS PASSENT EN DEMI-PRÉCISION")


if __name__ == "__main__":
    main()
