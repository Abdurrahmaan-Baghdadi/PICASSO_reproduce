#!/bin/bash
#SBATCH -J picasso-concept-steer
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Raise / remove SAE concepts and generate with Emb2Img (scripts/concept_steer.py).
# Submit from the repo root:
#   bash slurm/submit.sh concept-steer <slide file> <TRIDENT features .h5>   # tiles of one slide
#   bash slurm/submit.sh concept-steer test-pool                             # held-out test tiles (CCDI: private)
#   bash slurm/submit.sh concept-steer pairs                                 # Emb2Img test pairs (CCDI): private
# Every real run is private: Emb2Img is trained on CCDI tiles.
# CODES_CACHE (default: the concept job's cache.npz) fixes the raise strengths to the test-set
# reference and is the tile source of test-pool. CONCEPTS (comma-separated concept ids) is required;
# SAE, EMB2IMG, OUT and STEER_ARGS (e.g. "--mode raise --n-tiles 8") override.
set -euo pipefail
source slurm/common.sh
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
SAE=${SAE:-$OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt}
EMB2IMG=${EMB2IMG:-$OUTPUT_ROOT/emb2img_sd15_256/ema}
CODES_CACHE=${CODES_CACHE:-$OUTPUT_ROOT/concepts/sae_brain/cache.npz}
CACHE_ARGS=()
if [ -f "$CODES_CACHE" ]; then
  CACHE_ARGS=(--codes-cache "$CODES_CACHE")
else
  echo "no $CODES_CACHE: raise strengths come from the tile pool itself" >&2
fi
case "$1" in
  pairs)
    SRC=(--pairs "${PAIRS_DIR:-$DATA_ROOT/emb2img_pairs}")
    OUT=${OUT:-$OUTPUT_ROOT/concept_steer/test_pairs_PRIVATE}
    ;;
  test-pool)
    [ -f "$CODES_CACHE" ] || { echo "test-pool needs CODES_CACHE ($CODES_CACHE): run the concepts stage first" >&2; exit 1; }
    SRC=(--test-pool --data-root "$DATA_ROOT")
    OUT=${OUT:-$OUTPUT_ROOT/concept_steer/test_pool_PRIVATE} ;;
  *)
    SRC=(--slide "$1" --features "$2")
    OUT=${OUT:-$OUTPUT_ROOT/concept_steer/$(basename "$2" .h5)} ;;
esac
CONCEPTS=${CONCEPTS:?set CONCEPTS=<id>,<id>,... (comma-separated concept ids)}
echo "concepts $CONCEPTS  SAE $SAE  Emb2Img $EMB2IMG  reference ${CACHE_ARGS[1]:-pool}  -> $OUT"
python scripts/concept_steer.py --emb2img "$EMB2IMG" --sae "$SAE" --out "$OUT" --concepts "$CONCEPTS" \
  "${SRC[@]}" "${CACHE_ARGS[@]}" ${STEER_ARGS:-}
