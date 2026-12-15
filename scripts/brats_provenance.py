"""Stage 3 (docs/brats_path_plan.md): find each BraTS-Path patch's TCGA slide in our embedding store.

BraTS-Path patches come from TCGA-GBM/LGG slides whose tiles we embedded, but no slide ids are
published. Each patch's Virchow2 class token (stage 2) is compared with every TCGA tile of the store
(cosine, exact search on the GPU, in chunks); the top --k tiles give:
  slide_id     the slide of the best tile;   top1_cos  its cosine
  agree        share of the top k tiles from that slide
  assigned     top1_cos >= tau and agree >= --min-agree
  sae_split    the store split of that slide (train / val / test): did the SAE train on it?
  x, y         level-0 position of the best tile (with --tiles-dir)

tau comes from a null: --calib store tiles are searched with their whole slide left out, so their
best cosine is what a chance match with another slide reaches. tau = the (1 - --max-wrong) quantile of
that null, i.e. a patch whose slide is not in the store passes tau with probability --max-wrong.
margin = top1_cos minus the best cosine to another slide within the top k (a lower bound when all k
tiles come from one slide). Coherence check: patches of one source slide should land on one store
slide, so summary.json describes patches per assigned slide; with slide_hint in patches.parquet (a
TCGA barcode in the file names) the assignment is also checked against the hint.

With the organisers' slide IDs (BraTS 2026, stage 1 columns slide / patient), each organiser slide is
assigned by majority vote over its assigned patches: vote_slide_id, vote_share, vote_n and
sae_split_vote (the store split of the voted slide) for every patch of that slide, including patches that
were not assigned on their own. summary.json "organiser_check" says how clean that is: vote shares,
organiser slides that share a TCGA slide (should be none), and organiser patients whose slides vote
for more than one TCGA patient (should be none). Gate P1 then also has a slide form: >= 90% of
organiser slides with vote_share >= 0.9 and vote_n >= --min-vote.

Magnification: run stage 2 --sample at 0.5 and 0.25 um/px, run this on both (--out per run) and keep
the resolution with the higher assigned share and top1_cos (summary.json).

    python scripts/brats_provenance.py --patches $OUT/patches.parquet --patch-emb $OUT/embeddings/virchow2_um0.50 \\
        --store $DATA_ROOT/store/virchow2 --tiles-dir $DATA_ROOT/tiles --out $OUT/provenance
"""
import argparse, json, pathlib, sys, time

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import load_embeddings, patient_of

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--patches", required=True, type=pathlib.Path)
p.add_argument("--patch-emb", required=True, type=pathlib.Path, help="stage 2 Virchow2 output folder")
p.add_argument("--store", required=True, type=pathlib.Path, help="picasso.store folder of the same encoder")
p.add_argument("--field", default="cls")
p.add_argument("--projects", default="TCGA-GBM,TCGA-LGG", help="store projects to search ('' = all)")
p.add_argument("--tiles-dir", type=pathlib.Path, help="DATA_ROOT/tiles, for the x, y of the best tile")
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--k", type=int, default=10)
p.add_argument("--min-agree", type=float, default=0.5)
p.add_argument("--min-vote", type=int, default=20, help="assigned patches an organiser slide needs for gate P1 (slides)")
p.add_argument("--max-wrong", type=float, default=0.01)
p.add_argument("--calib", type=int, default=20000)
p.add_argument("--ref-chunk", type=int, default=1_000_000)
p.add_argument("--query-batch", type=int, default=4096)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()
dev = a.device
dt = torch.float16 if dev.startswith("cuda") else torch.float32
t_start = time.time()

# --- reference: TCGA rows of the store ---------------------------------------------------------
meta = json.loads((a.store / "metadata.json").read_text())
d = meta["fields"][a.field]["d"]
projects = [s for s in a.projects.split(",") if s]
segs = []   # (split, slide_id, project, file start, n)
mms = {}
for split in ("train", "val", "test"):
    idx = pl.read_parquet(a.store / f"{a.field}_{split}.index.parquet")
    if projects:
        idx = idx.filter(pl.col("project").is_in(projects))
    n_total = meta["fields"][a.field][f"n_{split}"]
    mms[split] = np.memmap(a.store / f"{a.field}_{split}.f16", dtype=np.float16, mode="r", shape=(n_total, d))
    segs += [(split, r["slide_id"], r["project"], r["start"], r["n"]) for r in idx.iter_rows(named=True)]
if not segs:
    sys.exit(f"no store slides of {projects} in {a.store}")
seg_n = np.array([s[4] for s in segs])
seg_off = np.concatenate([[0], np.cumsum(seg_n)])          # global reference id = seg_off[s] + row in slide
R = int(seg_off[-1])
slide_ids = [s[1] for s in segs]
print(f"reference: {len(segs):,} slides, {R:,} tiles ({', '.join(projects) or 'all projects'})", flush=True)


def ref_rows(g0: int, g1: int) -> np.ndarray:
    """Reference vectors with global ids [g0, g1)."""
    out = []
    s = int(np.searchsorted(seg_off, g0, side="right") - 1)
    g = g0
    while g < g1:
        split, _, _, start, n = segs[s]
        a0 = g - seg_off[s]
        a1 = min(n, g1 - seg_off[s])
        out.append(np.asarray(mms[split][start + a0:start + a1]))
        g += a1 - a0
        s += 1
    return np.concatenate(out)


def seg_of(gid: np.ndarray) -> np.ndarray:
    return np.searchsorted(seg_off, gid, side="right") - 1


# --- queries: patches, then calibration tiles ----------------------------------------------------
patches = pl.read_parquet(a.patches)
rows, X = load_embeddings(a.patch_emb, "cls")
if X.shape[1] != d:
    sys.exit(f"patch embeddings are {X.shape[1]}-d but the store is {d}-d: use the same encoder")
rng = np.random.default_rng(a.seed)
calib_g = np.sort(rng.choice(R, min(a.calib, R), replace=False))
calib_x = np.stack([ref_rows(int(g), int(g) + 1)[0] for g in calib_g]) if len(calib_g) else np.zeros((0, d), np.float16)
Q = np.concatenate([X, calib_x]).astype(np.float32)
nP = len(X)
lo = np.full(len(Q), -1, np.int64)                    # global id range [lo, hi) left out per query: own slide
hi = np.full(len(Q), -1, np.int64)
cs = seg_of(calib_g)
lo[nP:], hi[nP:] = seg_off[cs], seg_off[cs + 1]
q = torch.nn.functional.normalize(torch.from_numpy(Q), dim=1).to(dev, dt)
lo_t, hi_t = torch.from_numpy(lo).to(dev), torch.from_numpy(hi).to(dev)
cb = max(1, a.query_batch // 16)                       # smaller batches for the masked calibration queries
batches = [(b, min(nP, b + a.query_batch)) for b in range(0, nP, a.query_batch)] + \
          [(b, min(len(Q), b + cb)) for b in range(nP, len(Q), cb)]
best_v = torch.full((len(Q), a.k), -2.0, device=dev)
best_i = torch.full((len(Q), a.k), -1, dtype=torch.long, device=dev)

# --- exact top-k search, reference chunk by chunk ------------------------------------------------
t0 = time.time()
for g0 in range(0, R, a.ref_chunk):
    g1 = min(R, g0 + a.ref_chunk)
    ref = torch.nn.functional.normalize(torch.from_numpy(ref_rows(g0, g1).astype(np.float32)), dim=1).to(dev, dt)
    cols = torch.arange(g0, g1, device=dev)
    for b0, b1 in batches:
        s = (q[b0:b1] @ ref.T).float()
        if b0 >= nP:                                      # calibration tiles: own slide left out
            s.masked_fill_((cols[None] >= lo_t[b0:b1, None]) & (cols[None] < hi_t[b0:b1, None]), -2.0)
        v, i = s.topk(min(a.k, s.shape[1]), dim=1)
        allv = torch.cat([best_v[b0:b1], v], 1)
        alli = torch.cat([best_i[b0:b1], i + g0], 1)
        top = allv.topk(a.k, dim=1)
        best_v[b0:b1], best_i[b0:b1] = top.values, alli.gather(1, top.indices)
    print(f"searched {g1:,}/{R:,} reference tiles, {time.time() - t0:.0f} s", flush=True)

bv, bi = best_v.cpu().numpy(), best_i.cpu().numpy()
bseg = seg_of(bi)
top_seg = bseg[:, 0]
agree = (bseg == top_seg[:, None]).mean(1)
top1 = bv[:, 0]

other = np.where(bseg != top_seg[:, None], bv, -np.inf).max(1)
margin = top1 - np.where(np.isfinite(other), other, bv[:, -1])

# --- null (own slide left out) -> tau ------------------------------------------------------------
null = top1[nP:]
if len(null) < 100:
    sys.exit("too few calibration tiles for the null (--calib)")
tau = float(np.quantile(null, 1 - a.max_wrong))
curve = {f"q{q_:g}": float(np.quantile(null, q_)) for q_ in (0.5, 0.9, 0.95, 0.99, 0.999)}

# --- per patch -----------------------------------------------------------------------------------
p_seg = top_seg[:nP]
assigned = (top1[:nP] >= tau) & (agree[:nP] >= a.min_agree)
best_g = bi[:nP, 0]
row_in_slide = best_g - seg_off[p_seg]
res = pl.DataFrame({
    "row": rows, "patch_id": patches["patch_id"].gather(rows),
    "slide_id": [slide_ids[s] for s in p_seg], "project": [segs[s][2] for s in p_seg],
    "sae_split": [segs[s][0] for s in p_seg], "top1_cos": top1[:nP], "agree": agree[:nP], "margin": margin[:nP],
    "assigned": assigned, "tile_row": row_in_slide,
})
if a.tiles_dir:
    xs, ys = np.full(nP, -1, np.int64), np.full(nP, -1, np.int64)
    for sid in set(res["slide_id"]):
        f = a.tiles_dir / sid / "tiles.parquet"
        if f.exists():
            t = pl.read_parquet(f, columns=["x", "y"])
            m = (res["slide_id"] == sid).to_numpy()
            xs[m], ys[m] = t["x"].to_numpy()[row_in_slide[m]], t["y"].to_numpy()[row_in_slide[m]]
    res = res.with_columns(x=pl.Series(xs), y=pl.Series(ys))
hint = patches["slide_hint"].gather(rows)
res = res.with_columns(slide_hint=hint)
org_check = None
if "slide" in patches.columns and patches["slide"].gather(rows).is_not_null().any():
    res = res.with_row_index("_i").with_columns(org_slide=patches["slide"].gather(rows),
                                                org_patient=patches["patient"].gather(rows))
    split_of_slide = dict(res.select("slide_id", "sae_split").unique().iter_rows())
    asg_org = res.filter(pl.col("assigned") & pl.col("org_slide").is_not_null())
    vote = (asg_org.group_by("org_slide", "slide_id").len().sort(["org_slide", "len"], descending=[False, True])
            .group_by("org_slide", maintain_order=True)
            .agg(pl.col("slide_id").first().alias("vote_slide_id"),
                 (pl.col("len").first() / pl.col("len").sum()).alias("vote_share"),
                 pl.col("len").sum().alias("vote_n")))
    vote = vote.with_columns(sae_split_vote=pl.col("vote_slide_id").replace_strict(split_of_slide, default=None))
    res = res.join(vote, on="org_slide", how="left").sort("_i").drop("_i")
    org_slides = res["org_slide"].drop_nulls().n_unique()
    good = vote.filter((pl.col("vote_share") >= 0.9) & (pl.col("vote_n") >= a.min_vote))
    shared = vote.group_by("vote_slide_id").len().filter(pl.col("len") > 1)
    pv = res.filter(pl.col("org_patient").is_not_null() & pl.col("vote_slide_id").is_not_null()) \
        .select("org_patient", "vote_slide_id").unique()
    pv = pv.with_columns(tcga_patient=pl.col("vote_slide_id").map_elements(patient_of, return_dtype=pl.Utf8))
    multi = pv.group_by("org_patient").agg(pl.col("tcga_patient").n_unique().alias("k")).filter(pl.col("k") > 1)
    org_check = {
        "organiser_slides": int(org_slides), "voted_slides": vote.height,
        "vote_share_median": float(vote["vote_share"].median()) if vote.height else None,
        "slides_vote_share_ge_0.9_and_n_ge_min_vote": good.height,
        "organiser_slides_sharing_a_tcga_slide": int(shared["len"].sum()) if shared.height else 0,
        "organiser_patients_with_several_tcga_patients": multi.height,
        "voted_slides_by_sae_split": {str(k): int(v) for k, v in vote.group_by("sae_split_vote").len().iter_rows()},
        "gate_P1_slides_pass": bool(org_slides and good.height >= 0.9 * org_slides),
    }
a.out.mkdir(parents=True, exist_ok=True)
if org_check:
    vote.write_csv(a.out / "organiser_slide_votes.csv")
res.write_parquet(a.out / "provenance.parquet")

asg = res.filter(pl.col("assigned"))
hint_check = None
if hint.is_not_null().any():
    h = res.filter(pl.col("slide_hint").is_not_null() & pl.col("assigned"))
    same = [sid.upper().startswith(hh) for sid, hh in zip(h["slide_id"], h["slide_hint"])]
    hint_check = {"patches_with_hint_and_assigned": h.height, "agree_with_hint": float(np.mean(same)) if same else None}
summary = {
    "reference_slides": len(segs), "reference_tiles": R, "patches": nP, "k": a.k, "min_agree": a.min_agree,
    "max_wrong": a.max_wrong, "tau": tau, "null_tiles": int(len(calib_g)), "null_top1_quantiles": curve,
    "assigned_share": float(assigned.mean()), "top1_cos_median": float(np.median(top1[:nP])),
    "margin_median_assigned": float(np.median(margin[:nP][assigned])) if assigned.any() else None,
    "patches_per_assigned_slide": {k: float(v) for k, v in zip(("min", "median", "max"), np.percentile(
        asg.group_by("slide_id").len()["len"].to_numpy(), [0, 50, 100]))} if asg.height else None,
    "slides_found": int(asg["slide_id"].n_unique()),
    "assigned_by_sae_split": {k: int(v) for k, v in zip(*np.unique(asg["sae_split"].to_numpy(), return_counts=True))},
    "slides_by_sae_split": {s: int(asg.filter(pl.col("sae_split") == s)["slide_id"].n_unique()) for s in ("train", "val", "test")},
    "hint_check": hint_check, "organiser_check": org_check, "gate_P1_pass": bool(assigned.mean() >= 0.9),
    "seconds": time.time() - t_start,
}
(a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
print(f"gate P1 {'PASS' if summary['gate_P1_pass'] else 'FAIL'}: tau {tau}, {assigned.mean():.1%} of patches assigned "
      f"to {summary['slides_found']} slides")
