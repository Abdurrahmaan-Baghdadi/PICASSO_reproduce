#!/bin/bash
#SBATCH -J picasso-brats
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o slurm_logs/%x-%j.out
# BraTS-Path concept alignment (docs/brats_path_plan.md), stages 1-6. One stage per job:
#   inventory   patches.parquet + inventory.json from the unpacked release (CPU)
#   embed       patch embeddings of ENCODER at UM_PER_PX, one shard per array task (GPU)
#   parity      gate E1: re-embed tiles of DATA_ROOT slides and compare with the stored features (GPU)
#   provenance  each patch's TCGA slide from the Virchow2 store (GPU)
#   split       select / report (/ guide) by slide (CPU)
#   concepts    SAE codes of the patches for the SAEs in SAES (GPU)
#   align       per-class concept statistics for the first SAE in SAES (CPU)
# Submit with slurm/submit.sh brats-<stage> (or brats / brats-pilot). Settings (tacc.env or environment):
#   BRATS_RAW    unpacked release (default $WORK/brats_path/raw; stage 0 is scripts/brats_download.py)
#   BRATS_OUT    outputs (default $OUTPUT_ROOT/brats)
#   ENCODER      virchow2 | uni2 | conch (default virchow2); UM_PER_PX assumed patch resolution (0.5)
#   SAMPLE       embed only this many random patches (pilot), with EMB_TAG naming the output folder
#   SAES         space-separated SAE run names (default: ENCODER x32 k30 seeds 42 43 44)
#   MATCHES_DIR  compare job's matches_*.parquet (default $OUTPUT_ROOT/compare/sae_brain)
#   FRACTIONS    split shares (default select=0.5,report=0.5); ALIGN_ARGS extra brats_align.py options
# Outputs hold no images; keep them on $WORK and out of the repository.
set -euo pipefail
source slurm/common.sh
STAGE=${1:?stage: inventory | embed | parity | provenance | split | concepts | align}
BRATS_RAW=${BRATS_RAW:-$WORK/brats_path/raw}
BRATS_OUT=${BRATS_OUT:-$OUTPUT_ROOT/brats}
ENCODER=${ENCODER:-virchow2}
UM_PER_PX=${UM_PER_PX:-0.5}
EMB_TAG=${EMB_TAG:-${ENCODER}_um${UM_PER_PX}}
EMB=$BRATS_OUT/embeddings/$EMB_TAG
V2EMB=$BRATS_OUT/embeddings/${V2_TAG:-virchow2_um${UM_PER_PX}}
SAES=${SAES:-${ENCODER}_cls_x32_k30_seed42 ${ENCODER}_cls_x32_k30_seed43 ${ENCODER}_cls_x32_k30_seed44}
read -ra RUNS <<< "$SAES"
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
case "$STAGE" in
  inventory)
    python scripts/brats_inventory.py --raw "$BRATS_RAW" --out "$BRATS_OUT" ${INVENTORY_ARGS:-} ;;
  embed)
    python scripts/brats_embed.py --patches "$BRATS_OUT/patches.parquet" --raw "$BRATS_RAW" --encoder "$ENCODER" \
      --um-per-px "$UM_PER_PX" --out "$EMB" --sample "${SAMPLE:-0}" --workers "${EMBED_WORKERS:-32}" ;;
  parity)
    : "${DATA_ROOT:?set DATA_ROOT}"
    python scripts/brats_embed.py --encoder "$ENCODER" --parity --data-root "$DATA_ROOT" \
      --out "$BRATS_OUT/parity_$ENCODER" --parity-n "${PARITY_N:-2000}" ;;
  provenance)
    : "${DATA_ROOT:?set DATA_ROOT}"
    python scripts/brats_provenance.py --patches "$BRATS_OUT/patches.parquet" --patch-emb "$V2EMB" \
      --store "$DATA_ROOT/store/virchow2" --tiles-dir "$DATA_ROOT/tiles" \
      --out "$BRATS_OUT/provenance${PROV_TAG:+_$PROV_TAG}" ${PROVENANCE_ARGS:-} ;;
  split)
    python scripts/brats_split.py --patches "$BRATS_OUT/patches.parquet" \
      --provenance "$BRATS_OUT/provenance/provenance.parquet" --out "$BRATS_OUT/split" \
      --fractions "${FRACTIONS:-select=0.5,report=0.5}" ;;
  concepts)
    ARGS=()
    for r in "${RUNS[@]}"; do ARGS+=(--sae "$OUTPUT_ROOT/sae/$r/sae.pt"); done
    python scripts/brats_concepts.py --emb "$EMB" "${ARGS[@]}" --out "$BRATS_OUT/concepts/$EMB_TAG" ;;
  align)
    M=${MATCHES_DIR:-$OUTPUT_ROOT/compare/sae_brain}
    ARGS=()
    for r in "${RUNS[@]:1}"; do
      mf="$M/matches_${RUNS[0]}__$r.parquet"
      if [ -f "$mf" ]; then ARGS+=(--matches "$mf"); else echo "no seed stability with $r ($mf missing)" >&2; fi
    done
    python scripts/brats_align.py --codes "$BRATS_OUT/concepts/$EMB_TAG/codes_${RUNS[0]}.npz" \
      --patches "$BRATS_OUT/patches.parquet" --split "$BRATS_OUT/split/split.parquet" \
      --provenance "$BRATS_OUT/provenance/provenance.parquet" --emb "$EMB" \
      --sae "$OUTPUT_ROOT/sae/${RUNS[0]}/sae.pt" "${ARGS[@]}" --out "$BRATS_OUT/align/${RUNS[0]}" ${ALIGN_ARGS:-} ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
