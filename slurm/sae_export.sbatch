#!/bin/bash
#SBATCH -J picasso-sae-export
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 01:00:00
#SBATCH -o slurm_logs/%x-%j.out
# Package trained SAEs for the lab (UT Box, never GitHub): scripts/export_saes.py.
# Settings: EXPORT_RUNS main | all | comma list (default main), EXPORT_OUT (default
# $WORK/picasso_saes_<date>), EXPORT_ARGS extra options (e.g. --fp16).
set -euo pipefail
source slurm/common.sh
OUT=${EXPORT_OUT:-$WORK/picasso_saes_$(date +%F)}
python scripts/export_saes.py --runs "${EXPORT_RUNS:-main}" --out "$OUT" ${EXPORT_ARGS:-}
cd "$(dirname "$OUT")" && tar -cf "$(basename "$OUT").tar" "$(basename "$OUT")"
echo "archive: $(dirname "$OUT")/$(basename "$OUT").tar"
