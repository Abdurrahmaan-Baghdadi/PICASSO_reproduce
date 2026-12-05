# Tumour vs control tissue in SAE concepts: Digital Brain Tumour Atlas (DBTA)

Draft analysis plan and how to run it. Methods only; results stay outside the repository.

## Question

Which SAE concepts (Virchow2, seed-42 32x SAE, trained on TCGA-GBM/LGG and CCDI-MCI) are more or less
prevalent in brain tumour slides than in control (non-tumour) brain tissue, and do they hold up
across SAE seeds and against shuffled labels? Secondary: which concepts separate one tumour type from
the others.

## Data

DBTA v1.0 (Roetzer-Pejrimovsky et al., Sci Data 2022; EBRAINS): 3,115 H&E slides of 126 diagnoses,
including 47 control-tissue slides, all from one centre (Medical University of Vienna, 1995–2019),
one file per sample, sorted into folders by diagnosis. One centre is the main reason to use it: a
tumour vs control difference cannot come from scanner or site. It is not in the SAE's training data,
so it is also an external test of the concepts.

Things to check first (inventory, step 0):
- the folder layout and which folders hold the control slides, and what "control tissue" is (normal
  cortex, white matter, other);
- whether patient ids exist (several slides per patient would make the slide-level statistics too
  optimistic; bootstrap by patient if so);
- µm/px of the scans (NDPI from a 20x or 40x scanner); tiling resamples to 0.5 µm/px either way;
- the EBRAINS terms of use: whether DBTA tiles may appear in figures. Until checked, report numbers
  and use only TCGA tiles for pictures.

## Pipeline

| Step | What | Code | Where |
|---|---|---|---|
| 0 | Inventory and manifest: one row per slide, `project` = diagnosis folder, `group` = control or tumour | `scripts/make_dbta_manifest.py` | login node |
| 1 | Tissue mask and 256 px tiles at 0.5 µm/px, at most 2,000 random tiles per slide (seeded) | `picasso.tiling` with `require_ok=false`, `max_tiles_per_slide=2000` | CPU |
| 2 | Virchow2 class token per tile | `picasso.embed` (sharded over GPUs) | GPU |
| 3 | SAE codes per tile, summarised per slide: concept prevalence (share of tiles where active), mean activation, mean class token, reconstruction quality | `scripts/slide_concepts.py` | GPU (CPU works) |
| 4 | Association and classifier statistics | `scripts/concept_labels.py` | CPU |
| 5 | The strongest concepts go to the demo's expert review list (`--include`) and to top-tile grids | `demo/make_review_list.py`, `scripts/concept_tiles.py` | |

2,000 tiles per slide is enough for prevalence down to about 0.25% (5 tiles) and keeps the run to
about 6M tiles (an estimate of a few GPU-hours to embed; the pilot measures it); the cap is a seeded random
sample, so prevalence stays unbiased. Small control biopsies may have fewer tiles; the statistics
weight every slide equally.

Step 3 also records the SAE's explained variance on DBTA. If it is far below the value on our own
held-out test tiles (in the comparison report), the SAE does not fit DBTA well and the concept
statistics should be read with that in mind (gate G2: explained variance ≥ 0.75).

## Statistics (step 4)

For every concept active on at least `--min-slides` slides:
- **AUC** of the concept's slide prevalence for the target group (tumour vs control; and each
  diagnosis with at least `--min-class` slides vs all other tumours). AUC > 0.5: more prevalent in
  the target group.
- **p-value** from the Mann–Whitney U test (normal approximation with tie correction), and
  **Benjamini–Hochberg q** over all concepts tested for that contrast.
- **Permutation null**: labels shuffled `--n-perm` times (within the same group sizes); the number of
  concepts reaching the hit threshold under shuffled labels shows how many hits chance alone gives.
- **Bootstrap 95% CI** of the AUC for the top concepts, resampling patients (or slides when there are
  no patient ids), stratified by group.
- **Seed concordance** (when slide summaries for seeds 43 and 44 and their `matches_*.parquet` from
  the comparison job are given): the matched concept's AUC in each other seed. A hit should point the
  same way in both.
- **Hit** (declared before running, gate G4): q < 0.01, AUC ≥ 0.80 or ≤ 0.20, same direction in the
  other seeds when available, and hits at least 10 times the permutation-null mean.
- **Slide classifier** (gate G3): logistic regression with patient-grouped 5-fold cross-validation,
  on (a) the mean class token and (b) concept prevalence; macro AUC of each. Concepts should lose
  little against the raw embedding (G3: within 0.02).

Class balance: 47 control slides against about 3,000 tumour slides. AUC is insensitive to the
imbalance, but the CIs will be wide on the control side; report n per group with every number.

## Pitfalls to watch

- **What "control" means.** If control slides are mostly one region (e.g. cortex) and tumours come
  from many sites, region concepts will look like tumour concepts. Check the control slides' content
  and, if needed, compare against tumours of the same location only.
- **Tissue amount and quality.** Small biopsies, crush artifact and older slides (1995 onwards) may
  differ between groups. Report concepts that also predict scan year or tile count, and flag concepts
  that look like artifacts (blur, folds, pen) in review.
- **Many slides per patient** inflate significance; use patient-level resampling where ids exist.
- **Concepts from one seed** can be arbitrary; prefer concepts with a seed match (r ≥ 0.7).

## Outputs (all under `$OUTPUT_ROOT/dbta/`, private)

- `manifest.csv` (also used by tiling), `tiles/`, `embeddings/virchow2/`
- `slide_concepts_<sae>.npz`: slide ids, prevalence and mean activation [slides × concepts] (float16),
  mean class token, tile counts, explained variance
- `labels_<sae>/`: `associations_<contrast>.csv` (one row per concept), `classifier.csv`,
  `summary.json`, `run_info.json`

## Running it on Vista

```bash
# 0. inventory (login node): folders, slide counts and which ones the pattern marks as control
python scripts/make_dbta_manifest.py --slides-dir <DBTA root> --list
#    adjust --control-pattern if needed, then a pilot of 10 slides (2 controls) through every stage
python scripts/make_dbta_manifest.py --slides-dir <DBTA root> --sample 10 --out "$OUTPUT_ROOT/dbta_pilot/manifest.csv"
DBTA_DIR=<DBTA root> DBTA_OUT=$OUTPUT_ROOT/dbta_pilot SHARDS=1 bash slurm/submit.sh dbta
#    check: tiles/*/mask.png look right, slides_summary.parquet has the expected mpp and tile counts,
#    the embedding log's tiles/s (gate G1), slide_concepts_summary.json's explained variance (G2)
# 1-4. the full run
python scripts/make_dbta_manifest.py --slides-dir <DBTA root> --out "$OUTPUT_ROOT/dbta/manifest.csv"
DBTA_DIR=<DBTA root> bash slurm/submit.sh dbta          # or one stage: dbta-tile, dbta-embed, dbta-concepts, dbta-labels
```

The pilot's statistics mean nothing (10 slides); it is there to test reading the NDPI files, the tile
size in µm, the speed and the SAE fit before the full run. Run times above are estimates until the
pilot measures them. With `--metadata` (a CSV with patient ids), the bootstrap and the classifier's
folds keep each patient's slides together.

## Tested

On synthetic data (fake DBTA folders, embeddings built from a small test SAE's decoder with planted
concepts): a concept planted in one diagnosis is the top hit of that contrast with a bootstrap CI and
the same direction in a second SAE seed; shuffled labels give no hits and a classifier AUC near 0.5;
patient ids from `--metadata` group the bootstrap and folds; the submit chain and its checks run
with a stand-in sbatch. Not yet run on real DBTA slides or on TACC.
