"""Manifest of the Digital Brain Tumour Atlas (DBTA) slides, for tiling and for the tumour vs control
analysis (docs/dbta_tumour_vs_control.md).

DBTA keeps one slide file per sample in folders named by diagnosis. Every slide file under
--slides-dir becomes one row:

  slide_id   file name without extension (must be unique)
  file_name  file name
  project    folder path relative to --slides-dir (the diagnosis), so slides_dir/project/file_name
             is the file, as picasso.tiling expects
  group      "control" if the folder path matches --control-pattern (case-insensitive regex), else
             "tumour"
  patient    from --metadata if given, else the slide id (one slide per patient assumed)

    python scripts/make_dbta_manifest.py --slides-dir <DBTA root> --out <OUTPUT_ROOT>/dbta/manifest.csv
    python scripts/make_dbta_manifest.py --slides-dir <DBTA root> --list    # folders and counts only
    python scripts/make_dbta_manifest.py --slides-dir <DBTA root> --sample 10 --out <...>/manifest_pilot.csv

--metadata: optional CSV with a slide id or file name column (--meta-key) and any of patient, age,
sex, location, year; its columns are joined on. Check the printed folder list before trusting the
control/tumour split: --control-pattern decides it.
"""
import argparse, collections, csv, pathlib, random, re, sys

SLIDE_EXT = (".ndpi", ".svs", ".mrxs", ".scn", ".tif", ".tiff", ".vms", ".bif")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--slides-dir", required=True, type=pathlib.Path)
p.add_argument("--out", type=pathlib.Path, help="manifest CSV to write")
p.add_argument("--list", action="store_true", help="only print the folders and their slide counts")
p.add_argument("--control-pattern", default=r"control|normal|non.?neoplastic",
               help="regex on the folder path that marks control slides (default: %(default)s)")
p.add_argument("--metadata", type=pathlib.Path, help="optional CSV to join (patient, age, ...)")
p.add_argument("--meta-key", default="slide_id", help="column of --metadata holding the slide id or file name")
p.add_argument("--sample", type=int, help="pilot: keep only this many slides (seeded), a fifth of them controls")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

root = a.slides_dir.resolve()
files = sorted(f for f in root.rglob("*") if f.is_file() and f.suffix.lower() in SLIDE_EXT)
if not files:
    sys.exit(f"no slide files ({', '.join(SLIDE_EXT)}) under {root}")

ctrl = re.compile(a.control_pattern, re.I)
by_folder = collections.Counter(str(f.parent.relative_to(root)) for f in files)
print(f"{len(files):,} slide files in {len(by_folder)} folders under {root}")
for folder, n in sorted(by_folder.items(), key=lambda kv: (-kv[1], kv[0])):
    print(f"  {n:5d}  {'CONTROL ' if ctrl.search(folder) else '        '}{folder}")
n_ctrl = sum(n for folder, n in by_folder.items() if ctrl.search(folder))
print(f"control: {n_ctrl} slides in {sum(1 for f in by_folder if ctrl.search(f))} folders "
      f"(pattern {a.control_pattern!r}); tumour: {len(files) - n_ctrl}")
if a.list:
    sys.exit(0)
if not a.out:
    sys.exit("--out is required unless --list")

ids = collections.Counter(f.stem for f in files)
dup = [s for s, n in ids.items() if n > 1]
if dup:
    sys.exit(f"{len(dup)} slide ids occur more than once (e.g. {dup[:3]}): file names must be unique")

meta, meta_cols = {}, []
if a.metadata:
    with a.metadata.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    meta_cols = [c for c in rows[0] if c != a.meta_key]
    for r in rows:
        meta[pathlib.Path(r[a.meta_key]).stem] = r
    print(f"metadata: {len(meta):,} rows, columns {meta_cols}; matched {sum(f.stem in meta for f in files):,} slides")

if a.sample and a.sample < len(files):
    rnd = random.Random(a.seed)
    is_ctrl = lambda f: bool(ctrl.search(str(f.parent.relative_to(root))))
    c_files, t_files = [f for f in files if is_ctrl(f)], [f for f in files if not is_ctrl(f)]
    n_c = min(len(c_files), max(1, a.sample // 5))
    files = sorted(rnd.sample(c_files, n_c) + rnd.sample(t_files, min(len(t_files), a.sample - n_c)))
    print(f"pilot sample: {len(files)} slides ({n_c} control), seed {a.seed}")

cols = ["slide_id", "file_name", "project", "group", "patient"] + [c for c in meta_cols if c != "patient"]
a.out.parent.mkdir(parents=True, exist_ok=True)
with a.out.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    for f in files:
        folder = str(f.parent.relative_to(root))
        m = meta.get(f.stem, {})
        w.writerow({"slide_id": f.stem, "file_name": f.name, "project": folder,
                    "group": "control" if ctrl.search(folder) else "tumour",
                    "patient": m.get("patient") or f.stem, **{c: m.get(c, "") for c in meta_cols if c != "patient"}})
print(f"wrote {a.out} ({len(files):,} rows)")
