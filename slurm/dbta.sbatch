#!/bin/bash
#SBATCH -J picasso-dbta
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -o slurm_logs/%x-%j.out
# DBTA tumour vs control (docs/dbta_tumour_vs_control.md). One stage per job:
#   tile      tissue mask + at most MAX_TILES (2,000) random 256 px tiles at 0.5 um/px per slide (CPU)
#   embed     Virchow2 class tokens, one shard per array task (GPU)
#   concepts  per-slide concept summaries for the SAEs in SAES (GPU)
#   labels    tumour vs control and per-diagnosis statistics, seed concordance, classifiers (CPU)
# Submit with slurm/submit.sh dbta-<stage> (or dbta for all four in a chain). Settings:
#   DBTA_DIR       the DBTA slide root (tile)
#   DBTA_OUT       outputs (default $OUTPUT_ROOT/dbta); DBTA_MANIFEST (default $DBTA_OUT/manifest.csv,
#                  from scripts/make_dbta_manifest.py)
#   SAES           space-separated SAE run names, the first is analysed (default: Virchow2 x32 seeds 42 43 44)
#   MATCHES_DIR    the comparison job's matches_*.parquet (default $OUTPUT_ROOT/compare/sae_brain)
#   MAX_TILES, EMBED_WORKERS, LABEL_ARGS (extra concept_labels.py options)
# Outputs are private: report numbers only until the DBTA terms are checked.
set -euo pipefail
source slurm/common.sh
STAGE=${1:?stage: tile | embed | concepts | labels}
DBTA_OUT=${DBTA_OUT:-$OUTPUT_ROOT/dbta}
MANIFEST=${DBTA_MANIFEST:-$DBTA_OUT/manifest.csv}
SAES=${SAES:-virchow2_cls_x32_k30_seed42 virchow2_cls_x32_k30_seed43 virchow2_cls_x32_k30_seed44}
read -ra RUNS <<< "$SAES"
[ -f "$MANIFEST" ] || { echo "no manifest $MANIFEST: run scripts/make_dbta_manifest.py first" >&2; exit 1; }
case "$STAGE" in
  tile)
    : "${DBTA_DIR:?set DBTA_DIR to the DBTA slide root}"
    python -m picasso.tiling --config configs/data/tiling.yaml --set "slides_dir=$DBTA_DIR" "manifest=$MANIFEST" \
      "output_dir=$DBTA_OUT/tiles" require_ok=false "max_tiles_per_slide=${MAX_TILES:-2000}" \
      "workers=${SLURM_CPUS_ON_NODE:-16}" ;;
  embed)
    export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
    python -m picasso.embed --config configs/data/embed.yaml --set "tiles_dir=$DBTA_OUT/tiles" \
      "output_dir=$DBTA_OUT/embeddings/virchow2" "shard=${SLURM_ARRAY_TASK_ID:-0}" \
      "num_shards=${SLURM_ARRAY_TASK_COUNT:-1}" "num_workers=${EMBED_WORKERS:-32}" ;;
  concepts)
    ARGS=()
    for r in "${RUNS[@]}"; do ARGS+=(--sae "$OUTPUT_ROOT/sae/$r/sae.pt"); done
    python scripts/slide_concepts.py --manifest "$MANIFEST" --embeddings-dir "$DBTA_OUT/embeddings/virchow2" \
      "${ARGS[@]}" --out-dir "$DBTA_OUT" ;;
  labels)
    M=${MATCHES_DIR:-$OUTPUT_ROOT/compare/sae_brain}
    ARGS=()
    for r in "${RUNS[@]:1}"; do
      mf="$M/matches_${RUNS[0]}__$r.parquet"
      if [ -f "$DBTA_OUT/slide_concepts_$r.npz" ] && [ -f "$mf" ]; then
        ARGS+=(--other "$DBTA_OUT/slide_concepts_$r.npz" --matches "$mf")
      else
        echo "no seed concordance with $r (missing slide_concepts_$r.npz or $mf)" >&2
      fi
    done
    python scripts/concept_labels.py --manifest "$MANIFEST" --slide-concepts "$DBTA_OUT/slide_concepts_${RUNS[0]}.npz" \
      "${ARGS[@]}" --out-dir "$DBTA_OUT/labels_${RUNS[0]}" ${LABEL_ARGS:-} ;;
  *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
