"""Stage 1 (docs/brats_path_plan.md): one row per BraTS-Path patch, with its labels; plus a report of
what the release actually contains (gate A0).

The release layout is not documented before download, so labels are found in this order:
  1. --labels-csv, or a CSV/TSV under --raw whose id column matches the image file names, with either a
     label column (label / class / category / target / ...) or one 0/1 column per class code;
  2. a folder named after a class (CT, PN, ..., or the full name) on the patch's path;
  3. a class code as a separate token of the file name (e.g. ..._PN_0001.png).
Patches with none of these are unlabelled (e.g. the validation release). The release split
(train / val / test) comes from the path. A TCGA slide barcode in the path, if any, goes to
``slide_hint`` (then stage 3 checks provenance against it instead of only inferring it).

    python scripts/brats_inventory.py --raw $WORK/brats_path/raw --out $OUTPUT_ROOT/brats [--format png]

Writes ``patches.parquet`` (patch_id, path relative to --raw, release_split, labels '|'-joined,
lab_<C> booleans, labelled, n_labels, slide_hint) and ``inventory.json`` (counts per class and split,
multi-label share, image sizes and modes of a sample, examples of file names, what is still unknown).
"""
import argparse, collections, json, os, pathlib, re, sys

import numpy as np
import polars as pl
from PIL import Image

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import BACKGROUND, CLASSES, IMAGE_EXT, TCGA_SLIDE, norm_label

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--raw", required=True, type=pathlib.Path)
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--format", default="auto", choices=["auto", "png", "jpg"],
               help="the release has PNG and JPEG copies; auto = PNG if there are any")
p.add_argument("--labels-csv", type=pathlib.Path, help="label table, if auto-detection picks the wrong one")
p.add_argument("--sample", type=int, default=2000, help="images opened for size / mode statistics")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

LABEL_COLS = ("label", "labels", "class", "classes", "category", "target", "region", "subregion", "y")
ID_COLS = ("filename", "file_name", "file", "image", "image_id", "img", "patch", "patch_id", "name", "id", "path")


def split_of(rel: str) -> str:
    low = rel.lower()
    for key, name in (("train", "train"), ("valid", "val"), ("/val", "val"), ("test", "test")):
        if key in low:
            return name
    return "unknown"


# --- find the images ---------------------------------------------------------------------------
found = collections.defaultdict(list)
tables = []
for dirpath, _, names in os.walk(a.raw):
    for n in names:
        ext = os.path.splitext(n)[1].lower()
        rel = os.path.relpath(os.path.join(dirpath, n), a.raw)
        if ext in IMAGE_EXT:
            found[".jpg" if ext == ".jpeg" else ext].append(rel)
        elif ext in (".csv", ".tsv", ".txt"):
            tables.append(rel)
counts_by_ext = {k: len(v) for k, v in found.items()}
print("images by extension:", counts_by_ext, "| tables:", len(tables))
if not found:
    sys.exit(f"no images under {a.raw}")
fmt = a.format if a.format != "auto" else ("png" if ".png" in found else max(found, key=lambda k: len(found[k])).lstrip("."))
paths = sorted(found["." + fmt] if "." + fmt in found else [])
if not paths:
    sys.exit(f"no .{fmt} images; found {counts_by_ext}")
stems = [os.path.splitext(os.path.basename(r))[0] for r in paths]
print(f"using {len(paths):,} .{fmt} images")


# --- labels from a table -----------------------------------------------------------------------
def table_labels(rel: str) -> dict[str, set[str]] | None:
    path = a.raw / rel if not pathlib.Path(rel).is_absolute() else pathlib.Path(rel)
    if path.stat().st_size > 2e9:
        return None
    sep = "\t" if path.suffix == ".tsv" else ","
    try:
        df = pl.read_csv(path, separator=sep, infer_schema_length=0, truncate_ragged_lines=True)
    except Exception:
        return None
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = next((cols[c] for c in ID_COLS if c in cols), None)
    if id_col is None:
        return None
    keyset = set(stems)
    ids = [os.path.splitext(os.path.basename(str(v)))[0] for v in df[id_col].to_list()]
    hit = sum(i in keyset for i in ids[:500])
    if hit < max(1, min(len(ids), 500) // 2):
        return None
    out = {}
    lab_col = next((cols[c] for c in LABEL_COLS if c in cols), None)
    onehot = {c: cols[c.lower()] for c in (*CLASSES, BACKGROUND) if c.lower() in cols}
    if lab_col is not None:
        for i, v in zip(ids, df[lab_col].to_list()):
            labs = {norm_label(t) for t in re.split(r"[|;,+ ]+", str(v or "")) if t}
            out[i] = {l for l in labs if l}
    elif len(onehot) >= 3:
        cols_v = {c: df[col].to_list() for c, col in onehot.items()}
        for j, i in enumerate(ids):
            out[i] = {c for c, vals in cols_v.items() if str(vals[j]).strip() in ("1", "1.0", "True", "true")}
    else:
        return None
    return out


source = None
by_stem: dict[str, set[str]] = {}
for rel in ([str(a.labels_csv)] if a.labels_csv else tables):
    got = table_labels(rel)
    if got:
        by_stem, source = got, f"table:{rel}"
        break


def path_labels(rel: str) -> tuple[set[str], str | None]:
    parts = pathlib.PurePath(rel).parts
    for part in reversed(parts[:-1]):              # 2. class folder (nearest first)
        c = norm_label(part)
        if c:
            return {c}, "folder"
    toks = re.split(r"[_\-. ]+", os.path.splitext(parts[-1])[0])   # 3. token of the file name
    labs = {norm_label(t) for t in toks if len(t) == 2 or len(t) > 5}
    labs.discard(None)
    return (labs, "filename") if labs else (set(), None)


rows, src_count = [], collections.Counter()
for rel, stem in zip(paths, stems):
    if stem in by_stem:
        labs, src = by_stem[stem], source
    else:
        labs, src = path_labels(rel)
    src_count[src or "none"] += 1
    m = TCGA_SLIDE.search(rel)
    row = {"patch_id": os.path.splitext(rel)[0], "path": rel, "release_split": split_of("/" + rel),
           "labels": "|".join(sorted(labs)), "slide_hint": m.group(0).upper() if m else None}
    for c in CLASSES:
        row[f"lab_{c}"] = c in labs
    row["background"] = BACKGROUND in labs
    rows.append(row)
df = pl.DataFrame(rows)
df = df.with_columns(n_labels=pl.sum_horizontal([pl.col(f"lab_{c}") for c in CLASSES]).cast(pl.Int16))
df = df.with_columns(labelled=(pl.col("n_labels") > 0) | pl.col("background"))
a.out.mkdir(parents=True, exist_ok=True)
df.write_parquet(a.out / "patches.parquet")

# --- report ------------------------------------------------------------------------------------
rng = np.random.default_rng(a.seed)
sizes, modes, dpis = collections.Counter(), collections.Counter(), collections.Counter()
for i in rng.choice(len(paths), min(a.sample, len(paths)), replace=False):
    with Image.open(a.raw / paths[i]) as im:
        sizes[f"{im.width}x{im.height}"] += 1
        modes[im.mode] += 1
        dpis[str(im.info.get("dpi"))] += 1
per_split = {}
for s in sorted(set(df["release_split"])):
    d = df.filter(pl.col("release_split") == s)
    per_split[s] = {"patches": d.height, "labelled": int(d["labelled"].sum()),
                    "multi_label": int((d["n_labels"] > 1).sum()), "background": int(d["background"].sum()),
                    **{c: int(d[f"lab_{c}"].sum()) for c in CLASSES}}
info = {
    "raw": str(a.raw), "format": fmt, "images_by_extension": counts_by_ext, "n_patches": df.height,
    "label_source": dict(src_count), "per_release_split": per_split,
    "image_sizes_sample": dict(sizes.most_common(10)), "modes_sample": dict(modes), "dpi_sample": dict(dpis.most_common(5)),
    "with_slide_hint": int(df["slide_hint"].is_not_null().sum()),
    "distinct_slide_hints": int(df["slide_hint"].n_unique() - df["slide_hint"].is_null().any()),
    "example_paths": [paths[i] for i in rng.choice(len(paths), min(10, len(paths)), replace=False)],
    "tables_found": tables[:50],
    "still_unknown": ["magnification (um/px): decide with stage 3 (provenance) at 0.5 and 0.25 um/px",
                      "whether a label covers the whole patch or only its centre (2024 paper: central 128 px)"],
}
(a.out / "inventory.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps({k: info[k] for k in ("n_patches", "label_source", "per_release_split", "image_sizes_sample",
                                       "with_slide_hint")}, indent=2))
if not df["labelled"].any():
    print("WARNING: no labels found; pass --labels-csv", file=sys.stderr)
