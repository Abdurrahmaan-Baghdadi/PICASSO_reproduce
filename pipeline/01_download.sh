#!/usr/bin/env bash
# Stage 1: resumable, md5-checked download of all TCGA diagnostic slides from the GDC (open access).
# manifests/tcga_dx_all.csv (not in git) lists the slides, 11,901 / 13.2 TB at release. Build it from the GDC:
#   bash scripts/gdc_list.sh > list.tsv && python scripts/make_manifest.py --input list.tsv --out manifests/tcga_dx_all.csv
#   PAR=8 bash pipeline/01_download.sh
set -euo pipefail; cd "$(dirname "$0")/.."; source env.sh
MANIFEST=${MANIFEST:-manifests/tcga_dx_all.csv}
[ -f "$MANIFEST" ] || { echo "no $MANIFEST: build it with scripts/gdc_list.sh and scripts/make_manifest.py (see the comment above)" >&2; exit 1; }
cp "$MANIFEST" "$DATA_ROOT/manifest.csv"
bash scripts/download_gdc.sh "$DATA_ROOT/manifest.csv" "$DATA_ROOT/slides" "${PAR:-4}"
