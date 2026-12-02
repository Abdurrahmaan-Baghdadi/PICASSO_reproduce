#!/bin/bash
#SBATCH -J picasso-sae-recon-gen
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Gate G7: Emb2Img from the original class token vs from the SAE reconstruction (scripts/sae_recon_gen.py).
# Submit from the repo root: bash slurm/submit.sh sae-recon-gen
# SAE, EMB2IMG, PAIRS_DIR, OUT and RECON_ARGS (e.g. "--n 128 --steps 50") override the defaults.
# The test pairs are CCDI tiles: keep the outputs private.
set -euo pipefail
source slurm/common.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
SAE=${SAE:-$OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt}
EMB2IMG=${EMB2IMG:-$OUTPUT_ROOT/emb2img_sd15_256/ema}
PAIRS=${PAIRS_DIR:-$DATA_ROOT/emb2img_pairs}
OUT=${OUT:-$OUTPUT_ROOT/sae_recon_gen/$(basename "$(dirname "$SAE")")_PRIVATE}
echo "SAE $SAE  Emb2Img $EMB2IMG  pairs $PAIRS  -> $OUT"
python scripts/sae_recon_gen.py --emb2img "$EMB2IMG" --sae "$SAE" --pairs "$PAIRS" --out "$OUT" \
  --n 256 --steps 100 --guidance 4.5 ${RECON_ARGS:-}
echo "done: $OUT/summary.json and grid_real_orig_recon.jpg"
