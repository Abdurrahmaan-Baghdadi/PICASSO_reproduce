"""Stage 4 (docs/brats_path_plan.md): split labelled BraTS-Path patches by patient.

IDs (--ids auto = organiser if any labelled patch has an organiser patient ID, else tcga):
  organiser  the patient and slide IDs of the release's table (BraTS 2026: patient 0-125, slide 0-254),
             written as org-patient-<id> / org-slide-<id>;
  tcga       the provenance slide of assigned patches (stage 3), else the TCGA barcode in the file name
             (slide_hint); the patient is the first 12 characters of the barcode.
Units are patients (every slide of a patient lands in the same split), or slides with --unit slide.
Patches without a unit are left out of every split unless --unassigned select, because putting them in the report split could leak a slide or patient across splits.

Units are dealt greedily (largest first, ties in a seeded random order) to the split whose class counts
are furthest below its target share, so every class is spread over the splits in proportion:
  select   choose concepts, fit probes, train the BraTS decoder (stage 8)
  report   locked: every reported number comes from here
  guide    optional (Q4 only): labels that a guided arm may train on
The list of report units should be fixed once; record the printed sha256 in EXPERIMENTS.md and keep the
files on $WORK only (no data in the repository).

    python scripts/brats_split.py --patches $OUT/patches.parquet --provenance $OUT/provenance/provenance.parquet \\
        --out $OUT/split [--fractions select=0.4,guide=0.2,report=0.4]

Writes split.parquet (row, patch_id, slide, unit, split), split_units.csv (unit, split, slides, patches,
per-class counts) and split_summary.json (per split and class counts, units, sha256 of split_units.csv).
"""
import argparse, json, pathlib, sys

import numpy as np
import polars as pl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import CLASSES, label_matrix, patient_of, sha256_file

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--patches", required=True, type=pathlib.Path)
p.add_argument("--provenance", type=pathlib.Path, help="stage 3 provenance.parquet (else only slide_hint)")
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--fractions", default="select=0.5,report=0.5")
p.add_argument("--unassigned", default="none", choices=["none", "select"])
p.add_argument("--seed", type=int, default=0)
p.add_argument("--ids", default="auto", choices=["auto", "organiser", "tcga"])
p.add_argument("--unit", default="patient", choices=["patient", "slide"],
               help="what is kept together in one split and resampled by the bootstrap (default patient)")
a = p.parse_args()

frac = {k: float(v) for k, v in (kv.split("=") for kv in a.fractions.split(","))}
if "report" not in frac or "select" not in frac or abs(sum(frac.values()) - 1) > 1e-6:
    sys.exit("--fractions needs select and report (and optionally guide), summing to 1")

df = pl.read_parquet(a.patches).with_row_index("row").filter(pl.col("labelled"))
has_org = "patient" in df.columns and df["patient"].is_not_null().any()
ids = a.ids if a.ids != "auto" else ("organiser" if has_org else "tcga")
if ids == "organiser":
    if not has_org:
        sys.exit("--ids organiser: patches.parquet has no organiser patient IDs")
    pat = [None if v is None else f"org-patient-{v}" for v in df["patient"].to_list()]
    slide = [None if v is None else f"org-slide-{v}" for v in df["slide"].to_list()] if "slide" in df.columns else pat
    if a.unit == "slide" and all(v is None for v in slide):
        sys.exit("--unit slide: the organiser table has no slide IDs")
    unit = pat if a.unit == "patient" else slide
else:
    slide = df["slide_hint"].to_list()
    if a.provenance:
        prov = pl.read_parquet(a.provenance).filter(pl.col("assigned")).select("row", "slide_id")
        m = dict(zip(prov["row"].to_list(), prov["slide_id"].to_list()))
        slide = [m.get(r, h) for r, h in zip(df["row"].to_list(), slide)]
    unit = [patient_of(s) for s in slide] if a.unit == "patient" else slide
print(f"ids: {ids}, unit: {a.unit}", flush=True)
df = df.with_columns(slide=pl.Series(slide, dtype=pl.Utf8), unit=pl.Series(unit, dtype=pl.Utf8))
Y = np.concatenate([label_matrix(df), df["background"].to_numpy()[:, None]], 1).astype(np.int64)
cols = [*CLASSES, "BG"]

has = df["unit"].is_not_null().to_numpy()
units, inv = np.unique(df["unit"].to_numpy()[has].astype(str), return_inverse=True)
U = np.zeros((len(units), Y.shape[1]), np.int64)
np.add.at(U, inv, Y[has])
size = U.sum(1)
rng = np.random.default_rng(a.seed)
order = np.lexsort((rng.random(len(units)), -size))
names = list(frac)
target = np.array([frac[n] for n in names])
total = U.sum(0).astype(float) + 1e-9
have = np.zeros((len(names), U.shape[1]))
assign = np.empty(len(units), object)
for u in order:
    deficit = ((target[:, None] * total - have) / total * (U[u] > 0)).sum(1)   # how far below target, on this unit's classes
    s = int(np.argmax(deficit))
    assign[u] = names[s]
    have[s] += U[u]

split_of_unit = dict(zip(units, assign))
split = [split_of_unit.get(u) if u is not None else (a.unassigned if a.unassigned != "none" else None)
         for u in df["unit"].to_list()]
df = df.with_columns(split=pl.Series(split, dtype=pl.Utf8))
a.out.mkdir(parents=True, exist_ok=True)
df.select("row", "patch_id", "slide", "unit", "split").write_parquet(a.out / "split.parquet")
n_slides = dict(df.filter(pl.col("unit").is_not_null()).group_by("unit").agg(pl.col("slide").n_unique()).iter_rows())
ut = pl.DataFrame({"unit": units, "split": assign.astype(str), "slides": [n_slides[u] for u in units], "patches": size,
                   **{c: U[:, j] for j, c in enumerate(cols)}}).sort("split", "unit")
ut.write_csv(a.out / "split_units.csv")
digest = sha256_file(a.out / "split_units.csv")
summary = {"fractions": frac, "seed": a.seed, "ids": ids, "unit": a.unit, "slides": int(df["slide"].drop_nulls().n_unique()), "labelled_patches": df.height,
           "without_unit": int((~has).sum()), "unassigned_policy": a.unassigned, "units": len(units),
           "split_units_sha256": digest, "per_split": {}}
for n in names:
    d = df.filter(pl.col("split") == n)
    Yd = np.concatenate([label_matrix(d), d["background"].to_numpy()[:, None]], 1)
    summary["per_split"][n] = {"units": int((assign == n).sum()), "slides": int(d["slide"].n_unique()), "patches": d.height,
                               **{c: int(Yd[:, j].sum()) for j, c in enumerate(cols)}}
(a.out / "split_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary["per_split"], indent=2))
print(f"{len(units)} units ({a.unit}s), {(~has).sum():,} labelled patches without a unit ({a.unassigned}); "
      f"split_units.csv sha256 {digest}  <- record in EXPERIMENTS.md")
