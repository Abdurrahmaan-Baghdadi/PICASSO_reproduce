#!/bin/bash
#SBATCH -J picasso-concept-pixels
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Pixel measurements (nuclei, stain, blur) vs concept activations (scripts/concept_pixels.py).
# CPU only: reads the codes from the concepts job's cache.npz, so run that job first.
# Submit from the repo root with slurm/submit.sh concept-pixels <table.tsv>; PIXEL_ARGS go to the script
# and must name the concepts, e.g. PIXEL_ARGS="--concepts a:<id> a:<id> b:<id>".
set -euo pipefail
source slurm/common.sh
python -c "import openslide" || { echo "openslide is missing: pip install openslide-bin (in the $CONDA_ENV env)" >&2; exit 1; }
python scripts/concept_pixels.py "$1" --workers $(( ${SLURM_CPUS_ON_NODE:-16} > 40 ? 32 : 8 )) ${PIXEL_ARGS:-}
