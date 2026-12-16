#!/usr/bin/env bash
# TACC entry point. Fill in tacc.env once (cp tacc.env.example tacc.env), then from the repo root:
#   bash slurm/submit.sh setup    # login node, once: conda env, and checks of data, queues and allocation
#   bash slurm/submit.sh test     # small end-to-end run on the dev queues (60 slides, 9 tiny SAEs, comparison)
#   bash slurm/submit.sh all      # full run: data -> 21 SAEs -> comparison, each job waiting for the one before
# Single stages: data | sae <table.tsv> | compare <table.tsv> | concepts <table.tsv> (top tiles of
# shared and encoder-specific concepts; needs scripts/add_slide_paths.py) | concept-pixels <table.tsv>
# (nuclei, stain and blur measurements vs concepts, after concepts) | demo-shifted <slide> <features.h5>
# (finer concept maps for the demo) | concept-steer <slide> <features.h5> | test-pool | pairs (raise /
# remove concepts with Emb2Img, after emb2img) | sae-recon-gen (Emb2Img from the SAE reconstruction vs the
# original class token: gate G7, after emb2img). Extra arguments go to sbatch;
# DEPEND=<job id> starts a single stage after that job succeeds.
# BraTS-Path (docs/brats_path_plan.md): brats-download and brats-models (login node), brats-pilot,
# brats-parity, brats (inventory -> embed -> provenance -> split -> concepts -> align) or brats-<stage>.
# Lab sharing: sae-export packages SAE weights for UT Box (EXPORT_RUNS main|all|list; never GitHub).
# Emb2Img (Virchow2 only, after data): emb2img-download (login node, once), emb2img-test, emb2img
# (pairs -> merge -> train + eval), emb2img-train (resume or retrain on existing pairs).
set -euo pipefail; cd "$(dirname "$0")/.."
if [ -f tacc.env ]; then set -a; source tacc.env; set +a; fi
case "${SYSTEM:-ls6}" in
  ls6)   CPU_PART=${CPU_PART:-normal}; GPU_PART=${GPU_PART:-gpu-a100}; GPUS_PER_NODE=3
         TEST_CPU_PART=${TEST_CPU_PART:-development}; TEST_GPU_PART=${TEST_GPU_PART:-gpu-a100-dev} ;;
  vista) CPU_PART=${CPU_PART:-gg}; GPU_PART=${GPU_PART:-gh}; GPUS_PER_NODE=1
         TEST_CPU_PART=${TEST_CPU_PART:-gg}; TEST_GPU_PART=${TEST_GPU_PART:-gh-dev} ;;
  *) echo "SYSTEM must be ls6 or vista" >&2; exit 1 ;;
esac
export SYSTEM=${SYSTEM:-ls6} CPU_PART GPU_PART TEST_CPU_PART TEST_GPU_PART GPUS_PER_NODE
export HF_HOME=${HF_HOME:-$WORK/hf_cache}   # Hugging Face models for Emb2Img ($HOME is too small)
export CONDA_SH=${CONDA_SH:-$WORK/miniconda3/etc/profile.d/conda.sh} CONDA_ENV=${CONDA_ENV:-picasso}
mkdir -p slurm_logs

need() {
  for v; do
    [ -n "${!v:-}" ] || { echo "$v is not set: put it in tacc.env (template: tacc.env.example)" >&2; exit 1; }
  done
}
job() {   # submit; print only the job id (Vista's sbatch also prints a welcome banner on stdout)
  # Call as J=$(job ...): a failed sbatch then stops the script (set -e); inside echo "$(job ...)" it would not.
  local out id
  out=$(sbatch --parsable -A "$ALLOCATION" "$@")
  id=$(printf '%s\n' "$out" | grep -E '^[0-9]+(;.*)?$' | tail -n 1 || true)
  [ -n "$id" ] || { printf 'sbatch gave no job id:\n%s\n' "$out" >&2; exit 1; }
  echo "${id%%;*}"
}
after() { if [ -n "${1:-}" ]; then echo "--dependency=afterok:$1"; fi; }
rows() { echo $(($(wc -l < "$1") - 1)); }

submit_data() {      # submit_data <after job> [sbatch args]
  local dep=$1; shift
  job -p "$CPU_PART" $(after "$dep") "$@" slurm/prepare_data.sbatch
}
submit_sae() {       # submit_sae <table> <after job> [sbatch args]; TASKS nodes (default: one row per GPU)
  local tsv=$1 dep=$2; shift 2
  local per=${PER_NODE:-$GPUS_PER_NODE} n; n=$(rows "$tsv")
  local tasks=${TASKS:-$(((n + per - 1) / per))}
  PER_NODE=$per N_TASKS=$tasks job -p "$GPU_PART" --array=0-$((tasks - 1)) $(after "$dep") "$@" \
    slurm/sae_ablation.sbatch "$tsv"
}
submit_emb2img() {   # submit_emb2img <stage> <after job> [sbatch args]
  local stage=$1 dep=$2; shift 2
  job -J "picasso-emb2img-$stage" $(after "$dep") "$@" slurm/emb2img.sbatch "$stage"
}
submit_compare() {   # submit_compare <table> <after job> [sbatch args]
  local tsv=$1 dep=$2; shift 2
  job -p "$GPU_PART" $(after "$dep") "$@" slurm/compare.sbatch "$tsv"
}

what=${1:-}; shift || true
case $what in
  setup)
    exec bash slurm/setup.sh ;;

  test)
    need ALLOCATION TRIDENT_DIR DATA_ROOT OUTPUT_ROOT
    export DATA_ROOT=${DATA_ROOT}_test OUTPUT_ROOT=${OUTPUT_ROOT}_test
    export IMPORT_ARGS="--max-slides-per-project 30 --max-tiles-per-slide 2000"
    # The local smoke grid with CUDA instead of Apple's GPU. One node trains every row (dev queues
    # allow few jobs per user), then runs the comparison itself.
    sed 's/device=mps/device=cuda/g' ablations/smoke.tsv > ablations/smoke_tacc.tsv
    CPU_PART=$TEST_CPU_PART GPU_PART=$TEST_GPU_PART
    D=$(submit_data "" -t 01:00:00)
    S=$(TASKS=1 THEN_COMPARE=1 COMPARE_ARGS="--n-rows 10000 --probe-train-rows 20000" \
        submit_sae ablations/smoke_tacc.tsv "$D" -t 01:30:00)
    cat <<EOF
Test submitted to $CPU_PART / $GPU_PART:
  data  job $D   60 slides x 2,000 tiles -> $DATA_ROOT
  sae   job $S   9 tiny SAEs + comparison, starts after $D -> $OUTPUT_ROOT
Watch with: squeue -u \$USER     Logs: slurm_logs/
Passed when $OUTPUT_ROOT/compare/smoke_tacc/ has metrics.csv, matching.csv and probes.csv.
EOF
    ;;

  all)
    need ALLOCATION TRIDENT_DIR DATA_ROOT OUTPUT_ROOT
    D=$(submit_data "" "$@")
    S=$(submit_sae ablations/sae_brain.tsv "$D" "$@")
    C=$(submit_compare ablations/sae_brain.tsv "$S" "$@")
    cat <<EOF
Full run submitted to $CPU_PART / $GPU_PART:
  data     job $D   every paired slide -> $DATA_ROOT
  sae      job $S   $(rows ablations/sae_brain.tsv) SAEs, starts after $D -> $OUTPUT_ROOT/sae
  compare  job $C   starts after $S -> $OUTPUT_ROOT/compare/sae_brain
Watch with: squeue -u \$USER     Logs: slurm_logs/
If a job fails or times out, rerun the same command: finished slides and SAEs are skipped.
EOF
    ;;

  data)
    need ALLOCATION TRIDENT_DIR DATA_ROOT OUTPUT_ROOT
    J=$(submit_data "${DEPEND:-}" "$@")
    echo "data job $J" ;;
  sae)
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    TSV=${1:?usage: slurm/submit.sh sae <table.tsv>}; shift
    J=$(submit_sae "$TSV" "${DEPEND:-}" "$@")
    echo "sae job $J" ;;
  compare)
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    TSV=${1:?usage: slurm/submit.sh compare <table.tsv>}; shift
    J=$(submit_compare "$TSV" "${DEPEND:-}" "$@")
    echo "compare job $J" ;;
  concepts)
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    TSV=${1:?usage: slurm/submit.sh concepts <table.tsv>}; shift
    J=$(job -p "$GPU_PART" $(after "${DEPEND:-}") "$@" slurm/concepts.sbatch "$TSV")
    echo "concepts job $J" \
      "-> $OUTPUT_ROOT/concepts/$(basename "$TSV" .tsv)/index.html" ;;
  concept-pixels)
    # CPU job: nuclei / stain / blur measurements vs concept activations, on the concepts job's cache.
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    case " ${PIXEL_ARGS:-} " in *" --concepts "*) ;; *) echo "set PIXEL_ARGS=\"--concepts a:<id> ...\" before concept-pixels" >&2; exit 1 ;; esac
    TSV=${1:?usage: slurm/submit.sh concept-pixels <table.tsv>}; shift
    J=$(job -p "$CPU_PART" $(after "${DEPEND:-}") "$@" slurm/concept_pixels.sbatch "$TSV")
    echo "concept-pixels job $J" \
      "-> $OUTPUT_ROOT/concept_pixels/$(basename "$TSV" .tsv)/summary.csv" ;;
  demo-shifted)
    # GPU job: re-embed one (public) slide on shifted tile grids for the demo's finer concept maps.
    need ALLOCATION OUTPUT_ROOT
    SLIDE=${1:?usage: slurm/submit.sh demo-shifted <slide file> <TRIDENT features .h5>}
    FEAT=${2:?usage: slurm/submit.sh demo-shifted <slide file> <TRIDENT features .h5>}; shift 2
    for f in "$SLIDE" "$FEAT"; do [ -f "$f" ] || { echo "not a file: $f" >&2; exit 1; }; done
    J=$(job -p "$GPU_PART" $(after "${DEPEND:-}") "$@" slurm/demo_shifted.sbatch "$SLIDE" "$FEAT")
    echo "demo-shifted job $J" \
      "-> ${OUT:-$OUTPUT_ROOT/demo_shifted/$(basename "$FEAT" .h5)}" ;;
  concept-steer)
    # GPU job: raise / remove concepts and generate with Emb2Img (after emb2img). Tiles from one
    # slide, from the concept job's held-out test tiles ("test-pool") or from the Emb2Img test pairs
    # ("pairs"). Outputs are private either way: Emb2Img is trained on CCDI tiles.
    need ALLOCATION OUTPUT_ROOT
    : "${CONCEPTS:?set CONCEPTS=<id>,<id>,... (comma-separated concept ids) before concept-steer}"
    SRC=${1:?usage: slurm/submit.sh concept-steer <slide file> <TRIDENT features .h5> | test-pool | pairs}
    if [ "$SRC" = pairs ]; then
      need DATA_ROOT; shift
      ARGS=(pairs); DEST=${OUT:-$OUTPUT_ROOT/concept_steer/test_pairs_PRIVATE}
    elif [ "$SRC" = test-pool ]; then
      need DATA_ROOT; shift
      ARGS=(test-pool); DEST=${OUT:-$OUTPUT_ROOT/concept_steer/test_pool_PRIVATE}
    else
      FEAT=${2:?usage: slurm/submit.sh concept-steer <slide file> <TRIDENT features .h5>}; shift 2
      for f in "$SRC" "$FEAT"; do [ -f "$f" ] || { echo "not a file: $f" >&2; exit 1; }; done
      ARGS=("$SRC" "$FEAT"); DEST=${OUT:-$OUTPUT_ROOT/concept_steer/$(basename "$FEAT" .h5)}
    fi
    J=$(job -p "$GPU_PART" $(after "${DEPEND:-}") "$@" slurm/concept_steer.sbatch "${ARGS[@]}")
    echo "concept-steer job $J" \
      "-> $DEST" ;;
  sae-recon-gen)
    # GPU job: Emb2Img from SAE reconstructions vs original class tokens, on the test pairs (CCDI: private).
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    S=${SAE:-$OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt}
    J=$(job -p "$GPU_PART" $(after "${DEPEND:-}") "$@" slurm/sae_recon_gen.sbatch)
    echo "sae-recon-gen job $J" \
      "-> ${OUT:-$OUTPUT_ROOT/sae_recon_gen/$(basename "$(dirname "$S")")_PRIVATE}" ;;

  dbta-tile|dbta-embed|dbta-concepts|dbta-labels|dbta)
    # DBTA tumour vs control (docs/dbta_tumour_vs_control.md). Needs the manifest from
    # scripts/make_dbta_manifest.py at ${DBTA_MANIFEST:-$OUTPUT_ROOT/dbta/manifest.csv}; dbta-tile needs DBTA_DIR.
    # "dbta" submits all four stages, each waiting for the one before. SHARDS: embedding array size (4).
    need ALLOCATION OUTPUT_ROOT
    MANI=${DBTA_MANIFEST:-${DBTA_OUT:-$OUTPUT_ROOT/dbta}/manifest.csv}
    [ -f "$MANI" ] || { echo "no manifest $MANI: run scripts/make_dbta_manifest.py first" >&2; exit 1; }
    case $what in dbta|dbta-tile) need DBTA_DIR ;; esac
    SHARDS=${SHARDS:-4}
    dep=${DEPEND:-}
    for st in tile embed concepts labels; do
      [ "$what" = dbta ] || [ "$what" = "dbta-$st" ] || continue
      case $st in
        tile)     J=$(job -p "$CPU_PART" -t 12:00:00 $(after "$dep") "$@" slurm/dbta.sbatch tile) ;;
        embed)    J=$(job -p "$GPU_PART" -t 08:00:00 --array=0-$((SHARDS - 1)) $(after "$dep") "$@" slurm/dbta.sbatch embed) ;;
        concepts) J=$(job -p "$GPU_PART" -t 02:00:00 $(after "$dep") "$@" slurm/dbta.sbatch concepts) ;;
        labels)   J=$(job -p "$CPU_PART" -t 04:00:00 $(after "$dep") "$@" slurm/dbta.sbatch labels) ;;
      esac
      echo "dbta-$st job $J -> ${DBTA_OUT:-$OUTPUT_ROOT/dbta}"
      dep=$J
    done ;;

  sae-export)
    # Package SAE weights for the lab (scripts/export_saes.py): EXPORT_RUNS main|all|list, EXPORT_OUT, EXPORT_ARGS.
    J=$(job -p "$CPU_PART" "$@" slurm/sae_export.sbatch)
    echo "sae-export job $J" ;;

  brats-download)
    # Login node: stage 0 of docs/brats_path_plan.md. Needs Synapse access and a token in ~/.synapseConfig
    # (see scripts/brats_download.py). BRATS_ENTITY: Synapse id (e.g. syn74274097, BraTS 2026); DOWNLOAD_ARGS e.g.
    # "--list" first, then "--include '*Path*' --unzip". Long pulls: run inside tmux or screen.
    need BRATS_ENTITY
    set +u; source "$CONDA_SH"; conda activate "$CONDA_ENV"; set -u
    python scripts/brats_download.py --entity "$BRATS_ENTITY" --out "${BRATS_RAW:-$WORK/brats_path/raw}" ${DOWNLOAD_ARGS:-} ;;

  brats-models)
    # Login node, once: encoder weights for brats-embed into $HF_HOME (accept each model's terms on
    # huggingface.co with the account of `hf auth login` first; UNI2-h and CONCH are gated).
    set +u; source "$CONDA_SH"; conda activate "$CONDA_ENV"; set -u
    for m in paige-ai/Virchow2 MahmoodLab/UNI2-h ${BRATS_EXTRA_MODELS:-}; do
      python -c "from huggingface_hub import snapshot_download as s; s('$m'); print('ok $m')" || echo "could not get $m" >&2
    done ;;

  brats-pilot)
    # Magnification pilot: SAMPLE (2,000) patches embedded with Virchow2 at 0.5 and 0.25 um/px, provenance
    # for each; compare assigned_share in $BRATS_OUT/provenance_pilot_um*/summary.json, then set UM_PER_PX.
    need ALLOCATION OUTPUT_ROOT DATA_ROOT
    for um in 0.5 0.25; do
      J=$(SAMPLE=${SAMPLE:-2000} ENCODER=virchow2 UM_PER_PX=$um EMB_TAG=pilot_virchow2_um$um \
          job -p "$GPU_PART" -t 01:00:00 $(after "${DEPEND:-}") "$@" slurm/brats.sbatch embed)
      P=$(V2_TAG=pilot_virchow2_um$um PROV_TAG=pilot_um$um \
          job -p "$GPU_PART" -t 01:00:00 $(after "$J") "$@" slurm/brats.sbatch provenance)
      echo "pilot ${um} um/px: embed $J -> provenance $P"
    done ;;

  brats-inventory|brats-embed|brats-parity|brats-provenance|brats-split|brats-concepts|brats-align|brats)
    # BraTS-Path stages 1-6 (docs/brats_path_plan.md). "brats" chains inventory -> Virchow2 embed ->
    # provenance -> split -> concepts -> align. For UNI2: ENCODER=uni2 bash slurm/submit.sh brats-embed, then
    # brats-concepts and brats-align with ENCODER=uni2 (provenance and split are shared). SHARDS: embed array (4).
    need ALLOCATION OUTPUT_ROOT
    case $what in brats|brats-parity|brats-provenance) need DATA_ROOT ;; esac
    SHARDS=${SHARDS:-4}
    dep=${DEPEND:-}
    for st in inventory embed parity provenance split concepts align; do
      if [ "$what" = brats ]; then
        if [ "$st" = parity ]; then continue; fi
      elif [ "$what" != "brats-$st" ]; then
        continue
      fi
      case $st in
        inventory)  J=$(job -p "$CPU_PART" -t 04:00:00 $(after "$dep") "$@" slurm/brats.sbatch inventory) ;;
        embed)      J=$(job -p "$GPU_PART" -t 06:00:00 --array=0-$((SHARDS - 1)) $(after "$dep") "$@" slurm/brats.sbatch embed) ;;
        parity)     J=$(job -p "$GPU_PART" -t 01:00:00 $(after "$dep") "$@" slurm/brats.sbatch parity) ;;
        provenance) J=$(job -p "$GPU_PART" -t 04:00:00 $(after "$dep") "$@" slurm/brats.sbatch provenance) ;;
        split)      J=$(job -p "$CPU_PART" -t 00:30:00 $(after "$dep") "$@" slurm/brats.sbatch split) ;;
        concepts)   J=$(job -p "$GPU_PART" -t 02:00:00 $(after "$dep") "$@" slurm/brats.sbatch concepts) ;;
        align)      J=$(job -p "$CPU_PART" -t 08:00:00 $(after "$dep") "$@" slurm/brats.sbatch align) ;;
      esac
      echo "brats-$st job $J -> ${BRATS_OUT:-$OUTPUT_ROOT/brats}"
      dep=$J
    done ;;

  emb2img-download)
    # Login node, once: the diffusion, VAE and Virchow2 weights into $HF_HOME (jobs run offline).
    # Virchow2 is gated: accept its terms on huggingface.co/paige-ai/Virchow2, then `hf auth login`.
    set +u; source "$CONDA_SH"; conda activate "$CONDA_ENV"; set -u
    python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("stabilityai/sd-vae-ft-mse")
snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5",
                  allow_patterns=["model_index.json", "scheduler/*", "unet/config.json", "unet/diffusion_pytorch_model.safetensors"])
snapshot_download("paige-ai/Virchow2")
print("models ready")
PY
    python -c "import openslide; print('openslide', openslide.__library_version__)" \
      || echo "openslide is missing: pip install openslide-bin" >&2
    echo "cache: $HF_HOME" ;;

  emb2img-test)
    # 20,000 pairs, 100 steps, 64 samples on the dev queue: checks the stages and times a step.
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    export PAIRS_DIR=$DATA_ROOT/emb2img_pairs_test EMB2IMG_OUT=$OUTPUT_ROOT/emb2img_test N_TRAIN=20000 \
      TRAIN_ARGS="steps=100 save_every=100 log_every=10" SAMPLE_ARGS="n=64 num_steps=50"
    J=$(submit_emb2img all "${DEPEND:-}" -p "$TEST_GPU_PART" -t 01:30:00 "$@")
    echo "emb2img test job $J -> $EMB2IMG_OUT/eval/grid.jpg; its log ends with the time of the full schedule" ;;

  emb2img)
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    SHARDS=${SHARDS:-8}
    P=$(submit_emb2img pairs "${DEPEND:-}" -p "$GPU_PART" --array=0-$((SHARDS - 1)) "$@")
    M=$(submit_emb2img merge "$P" -p "$CPU_PART" -t 04:00:00 "$@")
    T=$(submit_emb2img train "$M" -p "$GPU_PART" -t 24:00:00 "$@")
    cat <<EOF
Emb2Img submitted:
  pairs  job $P   $SHARDS shards on $GPU_PART -> ${PAIRS_DIR:-$DATA_ROOT/emb2img_pairs}
  merge  job $M   starts after $P
  train  job $T   starts after $M, then sampling + eval -> ${EMB2IMG_OUT:-$OUTPUT_ROOT/emb2img_sd15_256}
Watch with: squeue -u \$USER     Logs: slurm_logs/picasso-emb2img-*
If training hits its time limit: bash slurm/submit.sh emb2img-train (resumes from the last checkpoint).
EOF
    ;;

  emb2img-train)
    need ALLOCATION DATA_ROOT OUTPUT_ROOT
    J=$(submit_emb2img train "${DEPEND:-}" -p "$GPU_PART" -t 24:00:00 "$@")
    echo "emb2img train job $J" ;;

  *) echo "usage: slurm/submit.sh setup | test | all | data | sae <table.tsv> | compare <table.tsv> | concepts <table.tsv> | concept-pixels <table.tsv> | demo-shifted <slide> <features.h5> | concept-steer <slide> <features.h5>|test-pool|pairs | sae-recon-gen | dbta[-tile|-embed|-concepts|-labels] | emb2img-download | emb2img-test | emb2img | emb2img-train" >&2; exit 1 ;;
esac
