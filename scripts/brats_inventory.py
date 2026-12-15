"""Stage 1 (docs/brats_path_plan.md): one row per BraTS-Path patch, with its labels, patient and slide;
plus a report of what the release actually contains (gate A0).

Two layouts are read (--layout auto picks tars if there are any .tar files under --raw):

tars     BraTS 2026 (Task 5): WebDataset shards, each sample a <key>.jpg and a <key>.cls holding a
         label code 0-9. Patches are not unpacked: patches.parquet keeps the shard path and the byte
         offset and size of each image inside it, and stages 1-2 read them from there (the shards must
         be uncompressed .tar). Codes become classes through --class-order (default: the paper's
         order CT PN MP NC IC WM LI DM PL, then BG). That default is an ASSUMPTION: check it against
         the release notes and the per-code counts in inventory.json before stage 2.
folders  BraTS 2024/2025: image files, labels from (in order) a table, a class-named folder, or a class
         code as a token of the file name.

Tables (CSV/TSV under --raw, or --labels-csv / --meta-csv) are matched to patches by file name or key
(folders and extensions stripped). A table supplies labels (a label column or one 0/1 column per class)
and/or the organisers' patient and slide IDs (columns whose names contain 'patient' and 'slide'); the
2026 release maps each labelled training patch to patient 0-125 and slide 0-254 this way. Those IDs
are anonymous (not TCGA barcodes): stage 4 splits by them, stage 3 still recovers the TCGA slide.
Large images (.tif/.tiff in the tars layout, e.g. the 2026 unlabelled whole-slide extracts) are listed in
inventory.json but are not patches.

    python scripts/brats_inventory.py --raw $WORK/brats_path/raw --out $OUTPUT_ROOT/brats [--class-order ...]

Writes patches.parquet (patch_id, path relative to --raw, tar_offset and tar_size (-1 for plain files),
release_split, label_code, labels '|'-joined, lab_<C>, background, n_labels, labelled, patient, slide,
slide_hint) and inventory.json (counts per class, code and split, image sizes of a sample, patients and
slides, examples, what is still unknown).
"""
import argparse, collections, json, os, pathlib, re, sys, tarfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import polars as pl

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import (BACKGROUND, CLASSES, DEFAULT_CODE_ORDER, IMAGE_EXT, TCGA_SLIDE, norm_label, open_patch,
                          stem_of)

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--raw", required=True, type=pathlib.Path)
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--layout", default="auto", choices=["auto", "tars", "folders"])
p.add_argument("--format", default="auto", choices=["auto", "png", "jpg"],
               help="folders layout: the 2024/2025 release has PNG and JPEG copies; auto = PNG if there are any")
p.add_argument("--class-order", default=",".join(DEFAULT_CODE_ORDER),
               help="tars layout: class of code 0, 1, ... (comma-separated; BG = background)")
p.add_argument("--labels-csv", type=pathlib.Path, help="label table, if auto-detection picks the wrong one")
p.add_argument("--meta-csv", type=pathlib.Path, help="patch -> patient / slide table, if auto-detection fails")
p.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 1), help="tars read in parallel")
p.add_argument("--sample", type=int, default=2000, help="images opened for size / mode statistics")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

LABEL_COLS = ("label", "labels", "class", "classes", "category", "target", "region", "subregion", "y")
ID_COLS = ("filename", "file_name", "file", "image", "image_id", "img", "patch", "patch_id", "patch_name", "name",
           "key", "__key__", "id", "path")
CODE_ORDER = [c.strip().upper() for c in a.class_order.split(",")]
bad = [c for c in CODE_ORDER if c not in (*CLASSES, BACKGROUND)]
if bad:
    sys.exit(f"--class-order: unknown classes {bad}; use {', '.join((*CLASSES, BACKGROUND))}")


def split_of(rel: str) -> str:
    """Release split from the first path token that names one ('BraTS-Path2026-Val-TARS' -> val)."""
    for t in re.split(r"[/_\-. ]+", rel.lower()):
        if t.startswith("train"):
            return "train"
        if t in ("val", "vali") or t.startswith("valid"):
            return "val"
        if t.startswith("test"):
            return "test"
    return "unknown"


def labels_of_code(code: str | None) -> set[str]:
    """Classes for one .cls text: an integer code through --class-order, or a class name or code."""
    if code is None or code == "":
        return set()
    out = set()
    for t in re.split(r"[|;, ]+", code.strip()):
        if re.fullmatch(r"\d+", t):
            i = int(t)
            if i >= len(CODE_ORDER):
                sys.exit(f"label code {i} but --class-order has only {len(CODE_ORDER)} classes")
            out.add(CODE_ORDER[i])
        elif norm_label(t):
            out.add(norm_label(t))
    return out


# --- what is under --raw -----------------------------------------------------------------------
found, tables, tars, big = collections.defaultdict(list), [], [], []
for dirpath, _, names in os.walk(a.raw):
    for n in names:
        rel = os.path.relpath(os.path.join(dirpath, n), a.raw)
        low = n.lower()
        ext = os.path.splitext(low)[1]
        if low.endswith((".tar.gz", ".tgz", ".tar.zst", ".tar.bz2")):
            sys.exit(f"{rel} is a compressed tar: unpack it to a plain .tar (patches are read by byte offset)")
        if ext == ".tar":
            tars.append(rel)
        elif ext in IMAGE_EXT:
            found[".jpg" if ext == ".jpeg" else ext].append(rel)
        elif ext in (".csv", ".tsv"):
            tables.append(rel)
layout = a.layout if a.layout != "auto" else ("tars" if tars else "folders")
print(f"layout {layout}: {len(tars)} tars, images by extension { {k: len(v) for k, v in found.items()} }, "
      f"{len(tables)} tables", flush=True)


# --- patches -----------------------------------------------------------------------------------
def scan_tar(rel: str) -> list[dict]:
    """One record per sample key in a WebDataset shard: image offset/size and the .cls text."""
    recs: dict[str, dict] = {}
    with tarfile.open(a.raw / rel, "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            d, base = os.path.split(m.name)
            stem, _, ext = base.partition(".")          # WebDataset: the key ends at the first dot of the name
            r = recs.setdefault(f"{d}/{stem}" if d else stem, {})
            ext = ext.lower()
            if ext in ("jpg", "jpeg", "png"):
                r.update(tar_offset=m.offset_data, tar_size=m.size)
            elif ext in ("cls", "txt", "label"):
                r["label_code"] = tf.extractfile(m).read().decode("utf-8", "replace").strip()
    out = []
    for key, r in recs.items():
        if "tar_offset" in r:
            out.append({"patch_id": key, "path": rel, "tar_offset": r["tar_offset"], "tar_size": r["tar_size"],
                        "label_code": r.get("label_code")})
    return out


if layout == "tars":
    if not tars:
        sys.exit(f"no .tar files under {a.raw}")
    recs = []
    with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        for i, got in enumerate(ex.map(scan_tar, sorted(tars))):
            recs.extend(got)
            if (i + 1) % 10 == 0 or i + 1 == len(tars):
                print(f"{i + 1}/{len(tars)} tars, {len(recs):,} patches", flush=True)
    big = sorted(r for ext in (".tif", ".tiff") for r in found.get(ext, []))
    fmt = "tar"
else:
    if not found:
        sys.exit(f"no images under {a.raw}")
    fmt = a.format if a.format != "auto" else ("png" if ".png" in found else max(found, key=lambda k: len(found[k])).lstrip("."))
    paths = sorted(found.get("." + fmt, []))
    if not paths:
        sys.exit(f"no .{fmt} images under {a.raw}")
    recs = [{"patch_id": os.path.splitext(r)[0], "path": r, "tar_offset": -1, "tar_size": -1, "label_code": None}
            for r in paths]
if not recs:
    sys.exit("no patches found")
stems = [stem_of(r["patch_id"]) for r in recs]
dup = len(stems) - len(set(stems))
print(f"{len(recs):,} patches ({fmt}); {dup:,} duplicate names", flush=True)


# --- tables: labels and / or patient and slide -------------------------------------------------
def read_table(rel: str) -> dict | None:
    path = pathlib.Path(rel) if pathlib.Path(rel).is_absolute() else a.raw / rel
    if path.stat().st_size > 4e9:
        return None
    try:
        df = pl.read_csv(path, separator="\t" if path.suffix == ".tsv" else ",", infer_schema_length=0,
                         truncate_ragged_lines=True)
    except Exception:
        return None
    cols = {c.lower().strip(): c for c in df.columns}
    id_col = next((cols[c] for c in ID_COLS if c in cols), None)
    if id_col is None:
        return None
    ids = [stem_of(v) for v in df[id_col].to_list()]
    keyset = set(stems)
    head = ids[:2000]
    if sum(i in keyset for i in head) < max(1, len(head) // 2):
        return None
    out = {"ids": ids, "labels": None, "patient": None, "slide": None, "name": rel}
    lab_col = next((cols[c] for c in LABEL_COLS if c in cols), None)
    onehot = {c: cols[c.lower()] for c in (*CLASSES, BACKGROUND) if c.lower() in cols}
    if lab_col is not None:
        out["labels"] = [labels_of_code(str(v)) if v is not None else set() for v in df[lab_col].to_list()]
    elif len(onehot) >= 3:
        vals = {c: df[col].to_list() for c, col in onehot.items()}
        out["labels"] = [{c for c, v in vals.items() if str(v[j]).strip() in ("1", "1.0", "True", "true")}
                         for j in range(df.height)]
    pcol = next((c for lc, c in cols.items() if "patient" in lc or lc in ("case", "case_id", "subject")), None)
    scol = next((c for lc, c in cols.items() if "slide" in lc or "wsi" in lc or "section" in lc), None)
    out["patient"] = df[pcol].to_list() if pcol else None
    out["slide"] = df[scol].to_list() if scol else None
    out["columns"] = {"id": id_col, "label": lab_col, "patient": pcol, "slide": scol}
    return out if (out["labels"] is not None or out["patient"] is not None or out["slide"] is not None) else None


cands = ([str(a.labels_csv)] if a.labels_csv else []) + ([str(a.meta_csv)] if a.meta_csv else []) + tables
label_table = meta_table = None
for rel in dict.fromkeys(cands):
    t = read_table(rel)
    if t is None:
        continue
    if label_table is None and t["labels"] is not None and (a.labels_csv is None or rel == str(a.labels_csv)):
        label_table = t
    if meta_table is None and (t["patient"] is not None or t["slide"] is not None) and \
            (a.meta_csv is None or rel == str(a.meta_csv)):
        meta_table = t
lab_by = dict(zip(label_table["ids"], label_table["labels"])) if label_table else {}
pat_by = dict(zip(meta_table["ids"], meta_table["patient"])) if meta_table and meta_table["patient"] else {}
sld_by = dict(zip(meta_table["ids"], meta_table["slide"])) if meta_table and meta_table["slide"] else {}
for t, what in ((label_table, "labels"), (meta_table, "patient/slide")):
    print(f"{what}: {t['name'] + ' ' + json.dumps(t['columns']) if t else 'no table'}", flush=True)


def path_labels(rel: str) -> tuple[set[str], str | None]:
    parts = pathlib.PurePath(rel).parts
    for part in reversed(parts[:-1]):              # class folder (nearest first)
        c = norm_label(part)
        if c:
            return {c}, "folder"
    toks = re.split(r"[_\-. ]+", os.path.splitext(parts[-1])[0])   # class code as a token of the file name
    labs = {norm_label(t) for t in toks if len(t) == 2 or len(t) > 5}
    labs.discard(None)
    return (labs, "filename") if labs else (set(), None)


rows, src_count = [], collections.Counter()
for r, stem in zip(recs, stems):
    if r["label_code"] is not None:
        labs, src = labels_of_code(r["label_code"]), "cls"
    elif stem in lab_by:
        labs, src = lab_by[stem], f"table:{label_table['name']}"
    elif layout == "folders":
        labs, src = path_labels(r["path"])
    else:
        labs, src = set(), None
    src_count[src or "none"] += 1
    m = TCGA_SLIDE.search(r["path"] + "/" + r["patch_id"])
    pt, sl = pat_by.get(stem), sld_by.get(stem)
    row = {**r, "release_split": split_of(r["path"]), "labels": "|".join(sorted(labs)),
           "patient": None if pt is None else str(pt), "slide": None if sl is None else str(sl),
           "slide_hint": m.group(0).upper() if m else None}
    for c in CLASSES:
        row[f"lab_{c}"] = c in labs
    row["background"] = BACKGROUND in labs
    rows.append(row)
df = pl.DataFrame(rows, schema_overrides={"tar_offset": pl.Int64, "tar_size": pl.Int64, "label_code": pl.Utf8,
                                          "patient": pl.Utf8, "slide": pl.Utf8, "slide_hint": pl.Utf8})
df = df.with_columns(n_labels=pl.sum_horizontal([pl.col(f"lab_{c}") for c in CLASSES]).cast(pl.Int16))
df = df.with_columns(labelled=(pl.col("n_labels") > 0) | pl.col("background"))
a.out.mkdir(parents=True, exist_ok=True)
df.write_parquet(a.out / "patches.parquet")

# --- report ------------------------------------------------------------------------------------
rng = np.random.default_rng(a.seed)
sizes, modes, dpis, unreadable = collections.Counter(), collections.Counter(), collections.Counter(), 0
for i in rng.choice(df.height, min(a.sample, df.height), replace=False):
    r = df.row(int(i), named=True)
    try:
        with open_patch(a.raw, r["path"], r["tar_offset"], r["tar_size"]) as im:
            sizes[f"{im.width}x{im.height}"] += 1
            modes[im.mode] += 1
            dpis[str(im.info.get("dpi"))] += 1
    except Exception:
        unreadable += 1
per_split = {}
for s in sorted(set(df["release_split"])):
    d = df.filter(pl.col("release_split") == s)
    per_split[s] = {"patches": d.height, "labelled": int(d["labelled"].sum()),
                    "multi_label": int((d["n_labels"] > 1).sum()), "background": int(d["background"].sum()),
                    **{c: int(d[f"lab_{c}"].sum()) for c in CLASSES},
                    "patients": int(d["patient"].drop_nulls().n_unique()), "slides": int(d["slide"].drop_nulls().n_unique())}
codes = df["label_code"].drop_nulls()
lab = df.filter(pl.col("labelled"))
per_patient = lab.filter(pl.col("patient").is_not_null()).group_by("patient").agg(
    pl.len().alias("n"), pl.col("slide").n_unique().alias("slides"))
info = {
    "raw": str(a.raw), "layout": layout, "format": fmt, "n_patches": df.height, "duplicate_names": dup,
    "tars": len(tars), "large_images": {"n": len(big), "examples": big[:5]},
    "label_source": dict(src_count),
    "class_order": CODE_ORDER, "class_order_is_default": a.class_order == ",".join(DEFAULT_CODE_ORDER),
    "label_code_counts": dict(sorted(collections.Counter(codes.to_list()).items())) if codes.len() else None,
    "label_table": label_table["name"] if label_table else None,
    "meta_table": {"name": meta_table["name"], "columns": meta_table["columns"]} if meta_table else None,
    "labelled_with_patient": int(lab["patient"].is_not_null().sum()),
    "labelled_with_slide": int(lab["slide"].is_not_null().sum()),
    "patches_per_patient": {k: float(v) for k, v in zip(("min", "median", "max"), np.percentile(
        per_patient["n"].to_numpy(), [0, 50, 100]))} if per_patient.height else None,
    "slides_per_patient_max": int(per_patient["slides"].max()) if per_patient.height else None,
    "per_release_split": per_split,
    "image_sizes_sample": dict(sizes.most_common(10)), "modes_sample": dict(modes),
    "dpi_sample": dict(dpis.most_common(5)), "unreadable_in_sample": unreadable,
    "with_slide_hint": int(df["slide_hint"].is_not_null().sum()),
    "example_patch_ids": [df["patch_id"][int(i)] for i in rng.choice(df.height, min(10, df.height), replace=False)],
    "tables_found": tables[:50],
    "still_unknown": ["magnification (um/px): decide with stage 3 (provenance) at 0.5 and 0.25 um/px",
                      "whether a label covers the whole patch or only its centre (2024 paper: central 128 px)"]
                     + (["label code order: --class-order is the ASSUMED default; confirm it from the release notes"]
                        if layout == "tars" and a.class_order == ",".join(DEFAULT_CODE_ORDER) else []),
}
(a.out / "inventory.json").write_text(json.dumps(info, indent=2) + "\n")
print(json.dumps({k: info[k] for k in ("n_patches", "label_source", "label_code_counts", "class_order",
                                       "labelled_with_patient", "per_release_split", "image_sizes_sample")}, indent=2))
if not df["labelled"].any():
    print("WARNING: no labels found; pass --labels-csv", file=sys.stderr)
if layout == "tars" and info["class_order_is_default"]:
    print("WARNING: label codes were mapped with the ASSUMED class order "
          f"{','.join(CODE_ORDER)}; confirm it before stage 2 (--class-order)", file=sys.stderr)
