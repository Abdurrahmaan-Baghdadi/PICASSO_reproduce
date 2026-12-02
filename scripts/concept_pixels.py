"""Do concept activations follow what the tissue looks like? Pixel measurements vs SAE concepts.

A concept's name (e.g. "dense, dark, irregular nuclei") comes from looking at its top
tiles. This script tests it with numbers measured from the tile pixels, on the test tiles that
scripts/concept_tiles.py already encoded (its cache.npz: the same 200,000 test tiles and the top-k
codes of both SAEs, so no GPU is needed):

  nuclei_per_mm2      nuclei per mm^2 of tissue (hematoxylin mask, touching nuclei split at
                      distance-transform peaks)
  nuclear_frac        share of the tissue covered by nuclei
  nucleus_area_um2    mean nucleus area (um^2, at 0.5 um/px)
  nucleus_area_cv     variation of nucleus size (std / mean): higher = more irregular size
  nucleus_solidity    mean area / convex-hull area: lower = more irregular shape
  h_od_nuclei         hematoxylin optical density inside nuclei: higher = darker nuclei
  e_od_stroma         eosin optical density outside nuclei: higher = pinker tissue
  white_frac          share of the tile that is background / empty
  sharpness           variance of the Laplacian: low = blurred (folds, out of focus)

For each concept (--concepts, side a = first SAE of the cache, b = second) it samples --per-bin
tiles from each of --bins activation quantiles of the tiles where the concept is active, plus one
shared random sample of --n-random test tiles (the baseline: mostly tiles where the concept is
off). --controls frequency-matched random concepts of the first concept get the same treatment.

Writes to --out:
  tiles.parquet      one row per measured tile: row, slide_id, project, x, y, the measurements, the
                     activation of every studied concept, and which samples it belongs to
  summary.csv        per concept x measurement x project group: mean in random tiles where the
                     concept is off, mean per activation bin, AUC top bin vs off, Spearman rho of
                     activation vs measurement on the active tiles (and on shuffled activations)
  recall.csv         random sample only: share of tiles with the concept active, per decile of
                     each measurement (does the concept fire on every tile that measures high?)
  masks.jpg          tile | nuclei mask for top-bin and random tiles: check the segmentation by eye
  check_tiles.npz    pixels and measurements of --check-tiles tiles, to recompute elsewhere
  run_info.json      git commit, arguments, input counts, hematoxylin threshold, timing

Tile images (CCDI is controlled access) stay in --out: do not publish masks.jpg or check_tiles.npz.

    python scripts/concept_pixels.py ablations/sae_brain.tsv
"""
import argparse, json, os, pathlib, subprocess, sys, time

import cv2
import numpy as np
import polars as pl
import torch
from PIL import Image
from scipy import ndimage, stats

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compare_saes import read_table                   # noqa: E402
from picasso.emb2img.pairs import TileItems            # noqa: E402

PX_UM = 0.5             # tiles are read at 256 px for 128 um (20x)
MIN_NUCLEUS_PX = 30     # 7.5 um^2: smaller hematoxylin specks are noise
# Ruifrok & Johnston H&E-DAB stain vectors (as scikit-image's rgb2hed)
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29], [0.07, 0.99, 0.11], [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED / np.linalg.norm(RGB_FROM_HED, axis=1, keepdims=True))
FEATURES = ["nuclei_per_mm2", "nuclear_frac", "nucleus_area_um2", "nucleus_area_cv", "nucleus_solidity",
            "h_od_nuclei", "e_od_stroma", "white_frac", "sharpness"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", type=pathlib.Path, help="the SAE table concept_tiles.py used")
    p.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path(os.environ.get("DATA_ROOT", "data")))
    p.add_argument("--output-root", type=pathlib.Path, default=pathlib.Path(os.environ.get("OUTPUT_ROOT", "outputs")))
    p.add_argument("--concepts-dir", type=pathlib.Path, default=None,
                   help="concept_tiles.py output with cache.npz (default: <output-root>/concepts/<table name>)")
    p.add_argument("--out", type=pathlib.Path, default=None, help="default: <output-root>/concept_pixels/<table name>")
    p.add_argument("--concepts", nargs="+", required=True,
                   help="a:<id> (first SAE of the cache) or b:<id>; the first one gets the controls")
    p.add_argument("--controls", type=int, default=5, help="frequency-matched random concepts for the first concept")
    p.add_argument("--bins", type=int, default=5, help="activation quantile bins of the active tiles")
    p.add_argument("--per-bin", type=int, default=100)
    p.add_argument("--n-random", type=int, default=5000, help="shared random test tiles (the baseline)")
    p.add_argument("--h-threshold", type=float, default=None,
                   help="hematoxylin OD threshold for nuclei (default: Otsu on the random tiles' tissue)")
    p.add_argument("--check-tiles", type=int, default=40)
    p.add_argument("--workers", type=int, default=8, help="processes reading slides")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


# --- measurements -------------------------------------------------------------------------
def stains(tile: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hematoxylin and eosin optical density of an RGB uint8 tile."""
    od = -np.log10(np.maximum(tile.astype(np.float32), 1) / 255.0)
    hed = np.maximum(od.reshape(-1, 3) @ HED_FROM_RGB, 0).reshape(*tile.shape[:2], 3)
    return hed[..., 0], hed[..., 1]


def tissue_mask(tile: np.ndarray) -> np.ndarray:
    return tile.mean(2) < 220


def nuclei_mask(h: np.ndarray, tissue: np.ndarray, thr: float, tile: np.ndarray | None = None) -> np.ndarray:
    m = (h > thr) & tissue
    if tile is not None:     # red blood cells: much more red than blue, never a nucleus
        m &= (tile[..., 0].astype(np.int16) - tile[..., 2]) < 40
    m = m.astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    m = ndimage.binary_fill_holes(m).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros(n, bool)
    keep[1:] = st[1:, cv2.CC_STAT_AREA] >= MIN_NUCLEUS_PX
    return keep[lab]


def measure(tile: np.ndarray, thr: float) -> dict:
    h, e = stains(tile)
    tissue = tissue_mask(tile)
    nuc = nuclei_mask(h, tissue, thr, tile)
    gray = cv2.cvtColor(tile, cv2.COLOR_RGB2GRAY)
    out = {"white_frac": 1 - tissue.mean(), "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var())}
    t_px = tissue.sum()
    if t_px < 0.05 * tissue.size:      # almost no tissue: nuclear measurements are undefined
        return out | {f: np.nan for f in FEATURES if f not in out}
    # touching nuclei: count distance-transform peaks, one per nucleus
    dist = cv2.distanceTransform(nuc.astype(np.uint8), cv2.DIST_L2, 3)
    peaks = (dist == ndimage.maximum_filter(dist, size=7)) & (dist >= 2)
    count = ndimage.label(peaks)[1]
    contours, _ = cv2.findContours(nuc.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    areas, solid = [], []
    for c in contours:
        a = cv2.contourArea(c)
        if a >= MIN_NUCLEUS_PX:
            areas.append(a)
            solid.append(a / max(cv2.contourArea(cv2.convexHull(c)), 1e-6))
    areas = np.array(areas)
    stroma = tissue & ~nuc
    return out | {
        "nuclei_per_mm2": count / (t_px * PX_UM ** 2 / 1e6),
        "nuclear_frac": nuc.sum() / t_px,
        "nucleus_area_um2": nuc.sum() * PX_UM ** 2 / count if count else np.nan,
        "nucleus_area_cv": areas.std() / areas.mean() if len(areas) >= 3 else np.nan,
        "nucleus_solidity": float(np.mean(solid)) if solid else np.nan,
        "h_od_nuclei": float(h[nuc].mean()) if nuc.any() else np.nan,
        "e_od_stroma": float(e[stroma].mean()) if stroma.any() else np.nan,
    }


def otsu_threshold(tiles: list[np.ndarray], n_px: int = 2_000_000, seed: int = 0) -> float:
    """Otsu threshold of hematoxylin OD over tissue pixels pooled from many tiles."""
    rng = np.random.default_rng(seed)
    vals = np.concatenate([stains(t)[0][tissue_mask(t)] for t in tiles])
    vals = rng.choice(vals, size=min(n_px, len(vals)), replace=False)
    hi = np.percentile(vals, 99.5)
    u8 = np.clip(vals / hi * 255, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return float(t / 255 * hi)


# --- statistics ---------------------------------------------------------------------------
def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(a positive tile measures higher than a negative one); 0.5 = no difference."""
    pos, neg = pos[~np.isnan(pos)], neg[~np.isnan(neg)]
    if len(pos) < 5 or len(neg) < 5:
        return np.nan
    r = stats.rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    ok = ~np.isnan(y)
    if ok.sum() < 10:
        return np.nan, np.nan
    r = stats.spearmanr(x[ok], y[ok])
    return float(r.statistic), float(r.pvalue)


def summarize(df: pl.DataFrame, studied: list[dict], bins: int, rng) -> tuple[pl.DataFrame, pl.DataFrame]:
    recs, recall = [], []
    groups = {"all": df, "CCDI": df.filter(pl.col("project").str.starts_with("CCDI")),
              "TCGA": df.filter(pl.col("project").str.starts_with("TCGA"))}
    for g, d in groups.items():
        rand = d.filter(pl.col("in_random"))
        for s in studied:
            col, tag = s["col"], s["tag"]
            off = rand.filter(pl.col(col) == 0)
            mine = d.filter(pl.col(f"bin_{tag}") > 0)
            if mine.height == 0:
                continue
            top = mine.filter(pl.col(f"bin_{tag}") == bins)
            act = mine[col].to_numpy()
            for f in FEATURES:
                y = mine[f].to_numpy()
                rho, p = spearman(act, y)
                rho_sh, _ = spearman(rng.permutation(act), y)
                rec = {"group": g, "concept": tag, "role": s["role"], "feature": f,
                       "n_active": mine.height, "n_off": off.height,
                       "n_slides_active": mine["slide_id"].n_unique(),
                       "mean_off": off[f].mean(), "mean_top_bin": top[f].mean(),
                       "auc_top_vs_off": auc(top[f].to_numpy(), off[f].to_numpy()),
                       "rho_active": rho, "p_rho": p, "rho_shuffled": rho_sh}
                for b in range(1, bins + 1):
                    rec[f"mean_bin{b}"] = mine.filter(pl.col(f"bin_{tag}") == b)[f].mean()
                recs.append(rec)
                if g == "all" and rand.height:
                    y_r, on = rand[f].to_numpy(), rand[col].to_numpy() > 0
                    ok = ~np.isnan(y_r)
                    if ok.sum() >= 100:
                        dec = np.digitize(y_r[ok], np.nanpercentile(y_r[ok], np.arange(10, 100, 10)))
                        for q in range(10):
                            sel = dec == q
                            recall.append({"concept": tag, "role": s["role"], "feature": f, "decile": q + 1,
                                           "n": int(sel.sum()), "n_active": int(on[ok][sel].sum()),
                                           "active_rate": float(on[ok][sel].mean()) if sel.any() else np.nan})
    return pl.DataFrame(recs), pl.DataFrame(recall)


def mask_sheet(tiles: list[np.ndarray], thr: float, labels: list[str], size: int = 160) -> Image.Image:
    from PIL import ImageDraw
    cols = 4
    rows = -(-len(tiles) // cols)
    im = Image.new("RGB", (cols * 2 * size, rows * (size + 16)), "white")
    d = ImageDraw.Draw(im)
    for k, (t, lab) in enumerate(zip(tiles, labels)):
        h, _ = stains(t)
        m = nuclei_mask(h, tissue_mask(t), thr, t)
        over = t.copy()
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(over, contours, -1, (0, 255, 0), 1)     # green outline per nucleus
        x, y = (k % cols) * 2 * size, (k // cols) * (size + 16)
        d.text((x + 2, y + 2), lab, fill="black")
        im.paste(Image.fromarray(t).resize((size, size)), (x, y + 16))
        im.paste(Image.fromarray(over).resize((size, size)), (x + size, y + 16))
    return im


# --- main ---------------------------------------------------------------------------------
def main() -> None:
    a = parse_args()
    t0 = time.time()
    rng = np.random.default_rng(a.seed)
    cdir = a.concepts_dir or a.output_root / "concepts" / a.table.stem
    out = a.out or a.output_root / "concept_pixels" / a.table.stem
    out.mkdir(parents=True, exist_ok=True)

    z = np.load(cdir / "cache.npz", allow_pickle=False)
    names, rows = [str(n) for n in z["names"]], z["rows"]
    codes = [(z[f"idx{j}"], z[f"val{j}"], int(z[f"d{j}"])) for j in range(2)]
    by_name = {r["run_name"]: r for r in read_table(a.table)}
    run = by_name[names[0]]
    ix = pl.read_parquet(a.data_root / "store" / run["store"] / f"{run['field']}_test.index.parquet")
    n_test = int(ix["n"].sum())
    pos = np.searchsorted(ix["start"].to_numpy(), rows, side="right") - 1
    slide_of = ix["slide_id"].to_numpy()[pos]
    local = rows - ix["start"].to_numpy()[pos]
    project_of = dict(zip(ix["slide_id"], ix["project"]))
    summary = pl.read_parquet(a.data_root / "tiles" / "slides_summary.parquet")
    path_of = {s: p for s, p in zip(summary["slide_id"], summary["path"]) if p}
    ok = np.array([s in path_of for s in slide_of])
    print(f"cache: {len(rows):,} of {n_test:,} test tiles, SAEs {names}; {ok.sum():,} have a slide file")

    def activation(side: int, c: int) -> np.ndarray:
        idx, val, _ = codes[side]
        return np.where(idx == c, val, 0).sum(1).astype(np.float32)

    studied = []
    for tok in a.concepts:
        side_s, _, c = tok.partition(":")
        if side_s not in ("a", "b") or not c.isdigit():
            raise SystemExit(f"--concepts entries are a:<id> or b:<id>, got {tok!r}")
        side = 0 if side_s == "a" else 1
        studied.append({"side": side, "concept": int(c), "role": "named", "tag": tok})
    # frequency-matched random controls for the first concept
    first = studied[0]
    idx0 = codes[first["side"]][0]
    freq = np.bincount(idx0.ravel(), minlength=codes[first["side"]][2]) / len(rows)
    f0 = freq[first["concept"]]
    taken = {s["concept"] for s in studied if s["side"] == first["side"]}
    pool = [c for c in np.flatnonzero((freq >= f0 / 2) & (freq <= 2 * f0)) if c not in taken]
    for c in rng.choice(pool, size=min(a.controls, len(pool)), replace=False):
        side_s = "a" if first["side"] == 0 else "b"
        studied.append({"side": first["side"], "concept": int(c), "role": "control", "tag": f"{side_s}:{int(c)}"})
    for s in studied:
        s["col"] = f"act_{s['tag'].replace(':', '_')}"
        s["act"] = activation(s["side"], s["concept"])
        s["freq"] = float((s["act"] > 0).mean())

    # samples: activation bins per concept + one shared random sample
    member = {}   # position in rows -> {"in_random": bool, "bin_<tag>": int}
    rand_pos = rng.choice(np.flatnonzero(ok), size=min(a.n_random, int(ok.sum())), replace=False)
    for i in rand_pos:
        member.setdefault(int(i), {})["in_random"] = True
    for s in studied:
        on = np.flatnonzero((s["act"] > 0) & ok)
        if len(on) < a.bins:
            print(f"warning: {s['tag']} is active on only {len(on)} tiles with a slide file; skipped")
            continue
        edges = np.quantile(s["act"][on], np.linspace(0, 1, a.bins + 1)[1:-1])
        b_of = np.digitize(s["act"][on], edges) + 1         # 1 = weakest, bins = strongest
        for b in range(1, a.bins + 1):
            cand = on[b_of == b]
            for i in rng.choice(cand, size=min(a.per_bin, len(cand)), replace=False):
                member.setdefault(int(i), {})[f"bin_{s['tag']}"] = b
    picked = np.array(sorted(member))

    tiles_tbl, keys = {}, []
    for i in picked:
        s = slide_of[i]
        if s not in tiles_tbl:
            tiles_tbl[s] = pl.read_parquet(a.data_root / "tiles" / s / "tiles.parquet").select("x", "y", "tile_l0")
        x, y, t = tiles_tbl[s].row(int(local[i]))
        keys.append((path_of[s], int(x), int(y), int(t)))
    print(f"reading {len(keys):,} tiles from {len(tiles_tbl):,} slides ({len(rand_pos):,} random)")
    loader = torch.utils.data.DataLoader(TileItems(keys, 256, 256), batch_size=32, num_workers=a.workers)
    pixels = [None] * len(keys)
    for px, j in loader:
        for p, k in zip(px.numpy(), j.tolist()):
            pixels[k] = p
    t_read = time.time() - t0

    k_of = {int(i): k for k, i in enumerate(picked)}
    thr = a.h_threshold if a.h_threshold is not None else otsu_threshold([pixels[k_of[int(i)]] for i in rand_pos], seed=a.seed)
    print(f"hematoxylin OD threshold {thr:.3f}")
    feats = [measure(p, thr) for p in pixels]

    recs = []
    for k, i in enumerate(picked):
        r = {"row": int(rows[i]), "slide_id": slide_of[i], "project": project_of[slide_of[i]],
             "x": keys[k][1], "y": keys[k][2], "in_random": member[int(i)].get("in_random", False)}
        r |= {f"bin_{s['tag']}": member[int(i)].get(f"bin_{s['tag']}", 0) for s in studied}
        r |= {s["col"]: float(s["act"][i]) for s in studied}
        recs.append(r | {f: float(feats[k][f]) for f in FEATURES})
    df = pl.DataFrame(recs).fill_nan(None)      # undefined measurements (almost no tissue) -> null
    df.write_parquet(out / "tiles.parquet")

    summ, recall = summarize(df, studied, a.bins, rng)
    summ.write_csv(out / "summary.csv")
    recall.write_csv(out / "recall.csv")

    # masks.jpg: 8 strongest-bin tiles of the first concept and 8 random tiles
    top_k = [k for k, i in enumerate(picked) if member[int(i)].get(f"bin_{first['tag']}") == a.bins][:8]
    rnd_k = [k_of[int(i)] for i in rand_pos[:8]]
    labels = [f"{first['tag']} top bin" for _ in top_k] + ["random" for _ in rnd_k]
    mask_sheet([pixels[k] for k in top_k + rnd_k], thr, labels).save(out / "masks.jpg", quality=90)
    chk = rng.choice(len(picked), size=min(a.check_tiles, len(picked)), replace=False)
    np.savez_compressed(out / "check_tiles.npz", pixels=np.stack([pixels[k] for k in chk]),
                        row=np.array([int(rows[picked[k]]) for k in chk]),
                        features=np.array([[feats[k][f] for f in FEATURES] for k in chk]),
                        feature_names=np.array(FEATURES), h_threshold=thr)

    git = lambda *c: subprocess.run(["git", *c], capture_output=True, text=True, cwd=pathlib.Path(__file__).parent).stdout.strip()
    try:
        commit, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--", "."))
    except OSError:
        commit, dirty = "", None
    info = {"git_commit": commit, "git_uncommitted_changes": dirty, "argv": sys.argv, "args": {k: str(v) for k, v in vars(a).items()},
            "cache": str(cdir / "cache.npz"), "sae_runs": names, "n_test_tiles": n_test,
            "n_cache_tiles": int(len(rows)), "n_cache_tiles_with_slide": int(ok.sum()),
            "n_measured": len(picked), "n_random": int(len(rand_pos)), "n_slides": len(tiles_tbl),
            "concepts": [{k: s[k] for k in ("tag", "role", "freq")} for s in studied],
            "h_threshold": thr, "px_um": PX_UM, "min_nucleus_px": MIN_NUCLEUS_PX,
            "undefined_share": {f: df[f].null_count() / df.height for f in FEATURES},
            "seconds_reading": round(t_read, 1), "seconds_total": round(time.time() - t0, 1)}
    (out / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")

    print(f"\n{first['tag']} (active on {first['freq']:.2%} of cache tiles): top bin vs random tiles where it is off")
    head = summ.filter((pl.col("group") == "all") & (pl.col("concept") == first["tag"]))
    for r in head.iter_rows(named=True):
        print(f"  {r['feature']:18s} off {r['mean_off']:9.3f}  top {r['mean_top_bin']:9.3f}  "
              f"AUC {r['auc_top_vs_off']:.2f}  rho {r['rho_active']:+.2f} (shuffled {r['rho_shuffled']:+.2f})")
    print(f"wrote {out}: tiles.parquet, summary.csv, recall.csv, masks.jpg, check_tiles.npz, run_info.json "
          f"({info['seconds_total']:.0f} s)")


if __name__ == "__main__":
    main()
