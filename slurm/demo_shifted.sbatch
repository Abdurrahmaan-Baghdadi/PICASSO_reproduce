#!/bin/bash
#SBATCH -J picasso-demo-shifted
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Finer concept maps for the demo: re-embed one slide on shifted tile grids (demo/embed_shifted.py).
# Submit from the repo root: bash slurm/submit.sh demo-shifted <slide file> <TRIDENT features .h5>
# Needs Virchow2 in $HF_HOME (bash slurm/submit.sh emb2img-download). SHIFT_ARGS go to the script (default --save-emb; SHIFT_ARGS="" skips the 0.8 GB embeddings).
set -euo pipefail
source slurm/common.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
SAE=${SAE:-$OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt}
OUT=${OUT:-$OUTPUT_ROOT/demo_shifted/$(basename "$2" .h5)}
echo "slide $1  features $2  SAE $SAE  -> $OUT"
python demo/embed_shifted.py --sae "$SAE" --slide "$1" --features "$2" --out "$OUT" \
  --workers $(( ${SLURM_CPUS_ON_NODE:-16} > 40 ? 32 : 8 )) ${SHIFT_ARGS---save-emb}
