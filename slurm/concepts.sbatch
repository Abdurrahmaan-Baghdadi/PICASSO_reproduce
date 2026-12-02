#!/bin/bash
#SBATCH -J picasso-concepts
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Top-activating test tiles of shared and encoder-specific concepts (scripts/concept_tiles.py).
# Submit from the repo root with slurm/submit.sh concepts <table.tsv>; CONCEPT_ARGS go to the script.
# Needs the slide files in tiles/slides_summary.parquet (scripts/add_slide_paths.py).
set -euo pipefail
source slurm/common.sh
python -c "import openslide" || { echo "openslide is missing: pip install openslide-bin (in the $CONDA_ENV env)" >&2; exit 1; }
python scripts/concept_tiles.py "$1" --device cuda --workers $(( ${SLURM_CPUS_ON_NODE:-16} > 20 ? 16 : 4 )) ${CONCEPT_ARGS:-}
