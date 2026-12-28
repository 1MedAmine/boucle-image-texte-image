#!/usr/bin/env bash
# Test de bout en bout sur un faux CUB minuscule, sans GPU et sans Internet (poids aléatoires).
# Vérifie que chaque script tourne, que les checkpoints se rechargent et que la boucle complète produit ses sorties.
#   bash tests/smoke_test.sh            (≈ 10 min sur 2 cœurs)
set -euo pipefail
cd "$(dirname "$0")/.."
T=${TMPDIR:-/tmp}/cubloop_smoke
rm -rf "$T" && mkdir -p "$T"
C="--workers 0 --no_pretrained"

python tests/make_fake_cub.py --out "$T/input" --classes 20 --per_class 12 --layout reed
python scripts/prepare_data.py --input_root "$T/input" --out_dir "$T/data" --workers 2
D="$T/data"

python scripts/train_clip.py --data_dir $D --out_dir $T/clip_main --epochs 1 --batch_size 16 $C
python scripts/train_clip.py --data_dir $D --out_dir $T/clip_judge --variant judge --epochs 1 --batch_size 16 --seed 1 $C
python scripts/train_attr_classifier.py --data_dir $D --out_dir $T/attr_clf --epochs 1 --batch_size 16 $C
python scripts/train_vae.py --data_dir $D --out_dir $T/vae --steps 20 --batch_size 4 --crop 64 --full_res_steps 5 \
    --batch_size_full 2 --ch 32 --disc_start 10 --eval_every 10 --perceptual_weight 0 --workers 0
python scripts/cache_latents.py --data_dir $D --vae_ckpt $T/vae/vae.pt --out $T/latents/latents.pt --batch_size 8
python scripts/train_ldm.py --data_dir $D --latents $T/latents/latents.pt --clip_ckpt $T/clip_main/best.pt \
    --vae_ckpt $T/vae/vae.pt --out_dir $T/ldm --steps 20 --batch_size 4 --base 32 --workers 0 --sample_every 10 \
    --sample_steps 4 --log_every 10 --snapshot_every 10
python scripts/train_ldm.py --data_dir $D --latents $T/latents/latents.pt --clip_ckpt $T/clip_main/best.pt \
    --out_dir $T/ldm_resume --init_from $T/ldm/last.pt --steps 30 --batch_size 4 --base 32 --workers 0 --log_every 10
python scripts/train_captioner.py --data_dir $D --out_dir $T/cap_tf --arch transformer --epochs 1 --batch_size 8 \
    --backbone efficientnet_b0 --max_steps 10 --val_images 16 $C
python scripts/train_captioner.py --data_dir $D --out_dir $T/cap_lstm --arch lstm --epochs 1 --batch_size 8 \
    --backbone efficientnet_b0 --max_steps 10 --val_images 16 $C
python scripts/train_scst.py --data_dir $D --init_ckpt $T/cap_tf/best.pt --clip_ckpt $T/clip_main/best.pt \
    --out_dir $T/cap_scst --epochs 1 --batch_size 8 --n_samples 3 --max_steps 5 --workers 0 --val_images 16
python scripts/eval_captioner.py --data_dir $D --ckpts lstm=$T/cap_lstm/best.pt,scst=$T/cap_scst/best.pt \
    --clip_ckpt $T/clip_main/best.pt --out_dir $T/eval_captioner --max_images 16 --batch_size 8 --beam 3
python scripts/eval_generator.py --data_dir $D --ldm_ckpt $T/ldm_resume/ldm_ema.pt --vae_ckpt $T/vae/vae.pt \
    --clip_ckpt $T/clip_main/best.pt --judge_ckpt $T/clip_judge/best.pt --guidance 1,4 --num_images 16 \
    --batch_size 8 --steps 4 --no_fid --out_dir $T/eval_generator
python scripts/run_loop.py --data_dir $D --captioner_ckpt $T/cap_scst/best.pt --clip_ckpt $T/clip_main/best.pt \
    --ldm_ckpt $T/ldm_resume/ldm_ema.pt --vae_ckpt $T/vae/vae.pt --judge_ckpt $T/clip_judge/best.pt \
    --attr_ckpt $T/attr_clf/best.pt --out_dir $T/loop --max_images 8 --batch_size 4 --n_gen 2 --steps 4 --beam 3

python scripts/reperes_boucle.py --data_dir $D --judge_ckpt $T/clip_judge/best.pt --attr_ckpt $T/attr_clf/best.pt \
    --vae_ckpt $T/vae/vae.pt --loop_images $T/loop/images --out_dir $T/reperes --max_images 8 --vae_images 8 --num_pairs 64 --batch_size 16
python scripts/verifie_memorisation.py --data_dir $D --images_dir $T/loop/images --judge_ckpt $T/clip_judge/best.pt \
    --out_dir $T/memorisation --reference 16
python scripts/analyse_boucle.py --loop_dir $T/loop --captions_dir $T/eval_captioner --out_dir $T/analyse --n_boot 200

test -f $T/loop/summary.json && test -f $T/loop/loop_examples.png && test -f $T/eval_captioner/metrics.csv
test -f $T/reperes/reperes.json && test -f $T/memorisation/memorisation.json && test -f $T/analyse/analyse.json
echo "SMOKE TEST OK : sorties dans $T"
