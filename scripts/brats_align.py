"""Stage 6 (docs/brats_path_plan.md): do single SAE concepts pick out the BraTS-Path classes? (Q1, Q2)

Labels are used only to evaluate. Per class (one vs rest; background patches are negatives):
  1. selection on the select slides: the concept with the highest AUC (activation = its SAE code, 0 when
     it is not among the patch's k active concepts), among seed-stable concepts (best-match r >= --stable-r
     in every --matches file) and, for reference, among all concepts;
  2. its AUC on the report slides, with a 95% CI from a bootstrap over report units (patients, from stage 4);
  3. within-slide AUC on report slides (class vs other classes inside each slide that has both), which
     slide, site and stain cannot explain;
  4. frequency-matched random concepts (share of them with a report AUC at least as high), and a
     selection null: labels permuted within select slides, best select AUC again (--n-perm runs);
  5. probes fitted on select, AUC on report: the top --top-sparse concepts, the raw embedding (--emb),
     the SAE reconstruction (--sae), each with a patient-bootstrap CI;
  6. report AUC of the chosen concept split by whether the SAE trained on the patch's slide (--provenance);
  7. precision@100 and, for single-label patches, NMI between top-1 concept and class.
Gates: G10 (PN, NC, MP: chosen stable concept report AUC >= 0.85 and within 0.1 of the raw probe),
G10b (their within-slide AUC >= 0.75).

    python scripts/brats_align.py --codes $OUT/concepts/codes_virchow2_cls_x32_k30_seed42.npz \\
        --patches $OUT/patches.parquet --split $OUT/split/split.parquet --provenance $OUT/provenance/provenance.parquet \\
        --emb $OUT/embeddings/virchow2_um0.50 --sae $OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt \\
        --matches $COMPARE/matches_virchow2_cls_x32_k30_seed42__virchow2_cls_x32_k30_seed43.parquet \\
        --matches $COMPARE/matches_virchow2_cls_x32_k30_seed42__virchow2_cls_x32_k30_seed44.parquet \\
        --out $OUT/align/virchow2_cls_x32_k30_seed42
    python scripts/brats_align.py --diff $OUT/align/<virchow2 run>/selected_scores.npz \\
        $OUT/align/<uni2 run>/selected_scores.npz --out $OUT/align/diff_virchow2_vs_uni2      # Q2, paired, by patient

Writes align.csv (one row per class), summary.json, selected_scores.npz (report-slide scores for --diff).
"""
import argparse, json, pathlib, sys, time

import numpy as np
import polars as pl
from scipy.stats import rankdata

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import CLASSES, UnitBootstrap, label_matrix, load_embeddings, weighted_auc

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--codes", type=pathlib.Path)
p.add_argument("--patches", type=pathlib.Path)
p.add_argument("--split", type=pathlib.Path)
p.add_argument("--provenance", type=pathlib.Path)
p.add_argument("--emb", type=pathlib.Path, help="stage 2 folder (raw-embedding probe)")
p.add_argument("--sae", type=pathlib.Path, help="sae.pt of --codes (reconstruction probe)")
p.add_argument("--matches", action="append", default=[], type=pathlib.Path,
               help="compare_saes matches parquet with concept_a = this SAE (seed stability); repeat")
p.add_argument("--stable-r", type=float, default=0.7)
p.add_argument("--min-active", type=int, default=20, help="concepts active on fewer select patches are skipped")
p.add_argument("--min-pos", type=int, default=20, help="classes with fewer positives in select or report are skipped")
p.add_argument("--within-min", type=int, default=5, help="positives and negatives a slide needs for within-slide AUC")
p.add_argument("--n-boot", type=int, default=500)
p.add_argument("--n-random", type=int, default=200)
p.add_argument("--n-perm", type=int, default=10)
p.add_argument("--probe-max", type=int, default=100_000, help="select patches used to fit each probe")
p.add_argument("--top-sparse", type=int, default=5)
p.add_argument("--diff", nargs=2, type=pathlib.Path, metavar=("A", "B"))
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
rng = np.random.default_rng(a.seed)
t_start = time.time()
a.out.mkdir(parents=True, exist_ok=True)


def auc_ci(x, y, boot: UnitBootstrap):
    """Point AUC and unit-bootstrap 95% CI; the value grouping is computed once for all draws."""
    u, inv = np.unique(x, return_inverse=True)

    def one(w):
        wp = np.bincount(inv, weights=w * y, minlength=len(u))
        wn = np.bincount(inv, weights=w * ~y, minlength=len(u))
        n1, n0 = wp.sum(), wn.sum()
        return np.nan if n1 <= 0 or n0 <= 0 else float((wp * (np.cumsum(wn) - wn + 0.5 * wn)).sum() / (n1 * n0))

    vals = np.array([one(w) for w in boot.weights()])
    vals = vals[np.isfinite(vals)]
    lo, hi = (np.percentile(vals, [2.5, 97.5]) if len(vals) else (np.nan, np.nan))
    return one(np.ones(len(x))), float(lo), float(hi)


# --- Q2: paired difference of two runs --------------------------------------------------------
if a.diff:
    A, B = (np.load(f, allow_pickle=True) for f in a.diff)
    common, ia, ib = np.intersect1d(A["rows"], B["rows"], return_indices=True)
    units, Y = A["units"][ia], A["Y"][ia].astype(bool)
    boot = UnitBootstrap(units, a.n_boot, a.seed)
    out = []
    for key in ("concept", "sparse", "raw", "recon"):
        if key not in A.files or key not in B.files:
            continue
        for c, cls in enumerate(CLASSES):
            sa, sb = A[key][ia, c], B[key][ib, c]
            if not (np.isfinite(sa).all() and np.isfinite(sb).all()) or Y[:, c].sum() < a.min_pos:
                continue
            d = [weighted_auc(sa, Y[:, c], w) - weighted_auc(sb, Y[:, c], w) for w in boot.weights()]
            d = np.array([v for v in d if v == v])
            out.append({"score": key, "class": cls, "auc_A": weighted_auc(sa, Y[:, c]), "auc_B": weighted_auc(sb, Y[:, c]),
                        "diff": weighted_auc(sa, Y[:, c]) - weighted_auc(sb, Y[:, c]),
                        "ci_lo": float(np.percentile(d, 2.5)), "ci_hi": float(np.percentile(d, 97.5))})
    pl.DataFrame(out).write_csv(a.out / "diff.csv")
    (a.out / "diff_info.json").write_text(json.dumps({"A": str(a.diff[0]), "B": str(a.diff[1]), "patches": int(len(common)),
                                                     "n_boot": a.n_boot}, indent=2) + "\n")
    print(pl.DataFrame(out))
    sys.exit(0)

for need in ("codes", "patches", "split"):
    if getattr(a, need) is None:
        sys.exit(f"--{need} is required")

# --- data ----------------------------------------------------------------------------------------
Z = np.load(a.codes)
d_sae = int(Z["d_sae"])
patches = pl.read_parquet(a.patches)
split = pl.read_parquet(a.split).filter(pl.col("split").is_in(["select", "report"]))
pos = {r: i for i, r in enumerate(Z["rows"].tolist())}
slide_col = "slide" if "slide" in split.columns else "unit"   # older split files have slide units only
keep = [(r, s, u, sl) for r, s, u, sl in split.select("row", "split", "unit", slide_col).iter_rows() if r in pos]
if not keep:
    sys.exit("no patch of the split has codes")
prow = np.array([r for r, *_ in keep])
is_rep = np.array([s == "report" for _, s, *_ in keep])
unit = np.array([u for _, _, u, _ in keep], dtype=object)      # bootstrap unit (patient)
slide = np.array([sl for *_, sl in keep], dtype=object)      # within-slide AUC and permutation groups
ci_ = np.array([pos[r] for r in prow])
IDX, VAL = Z["idx"][ci_], Z["val"][ci_].astype(np.float32)
Y = label_matrix(patches)[prow]
n, k = IDX.shape
sel = ~is_rep
print(f"{n:,} patches ({sel.sum():,} select, {is_rep.sum():,} report), {len(set(unit))} units, {len(set(slide))} slides, d_sae {d_sae:,}", flush=True)

stable = np.ones(d_sae, bool)
for m in a.matches:
    t = pl.read_parquet(m, columns=["concept_a", "corr"])
    r = np.full(d_sae, -np.inf)
    r[t["concept_a"].to_numpy()] = t["corr"].to_numpy()
    stable &= r >= a.stable_r
print(f"seed-stable concepts: {stable.sum():,}" + ("" if a.matches else " (no --matches: no stability filter)"))

# sparse layout: entries sorted by concept
fi = np.repeat(np.arange(n), k)
fj, fv = IDX.ravel(), VAL.ravel()
order = np.argsort(fj, kind="stable")
fi, fj, fv = fi[order], fj[order], fv[order]
ptr = np.searchsorted(fj, np.arange(d_sae + 1))


def all_aucs(mask, Yc):
    """AUC of every concept for every class on the patches in mask (off = 0, ties count half)."""
    N = int(mask.sum())
    n1 = Yc[mask].sum(0).astype(float)
    n0 = N - n1
    res = np.full((d_sae, Yc.shape[1]), np.nan)
    nact = np.zeros(d_sae, np.int64)
    for j in np.flatnonzero(np.diff(ptr)):
        ii = fi[ptr[j]:ptr[j + 1]]
        mk = mask[ii]
        ii, v = ii[mk], fv[ptr[j]:ptr[j + 1]][mk]
        nact[j] = len(ii)
        if len(ii) < a.min_active:
            continue
        z = N - len(ii)
        rc = rankdata(v) + np.where(v > 0, z, 0)
        zero_rank = (v < 0).sum() + (z + 1) / 2
        Ya = Yc[ii].astype(float)
        rpos = rc @ Ya + (n1 - Ya.sum(0)) * zero_rank
        with np.errstate(invalid="ignore", divide="ignore"):
            res[j] = (rpos - n1 * (n1 + 1) / 2) / (n1 * n0)
    return res, nact


def dense(j, mask):
    x = np.zeros(n, np.float32)
    ii = fi[ptr[j]:ptr[j + 1]]
    x[ii] = fv[ptr[j]:ptr[j + 1]]
    return x[mask]


t0 = time.time()
auc_sel, nact_sel = all_aucs(sel, Y)
print(f"select AUCs for {np.isfinite(auc_sel[:, 0]).sum():,} concepts in {time.time() - t0:.0f} s", flush=True)
freq_sel = nact_sel / max(sel.sum(), 1)
# self-check: the sparse rank computation equals a plain AUC on dense activations
chk = [j for j in np.flatnonzero(np.isfinite(auc_sel[:, 0]))[:20]]
for j in chk:
    for c in range(len(CLASSES)):
        if 0 < Y[sel, c].sum() < sel.sum():
            ref_auc = weighted_auc(dense(j, sel), Y[sel, c])
            if abs(ref_auc - auc_sel[j, c]) > 1e-6:
                sys.exit(f"AUC self-check failed: concept {j} class {CLASSES[c]}: {auc_sel[j, c]} vs {ref_auc}")
print(f"AUC self-check passed on {len(chk)} concepts", flush=True)
classes = [c for c in range(len(CLASSES)) if Y[sel, c].sum() >= a.min_pos and Y[is_rep, c].sum() >= a.min_pos]
skipped = [CLASSES[c] for c in range(len(CLASSES)) if c not in classes]
if skipped:
    print("too few positives, skipped:", skipped)
chosen = {}
for c in classes:
    col = np.where(stable & np.isfinite(auc_sel[:, c]), auc_sel[:, c], -np.inf)
    col_any = np.where(np.isfinite(auc_sel[:, c]), auc_sel[:, c], -np.inf)
    chosen[c] = {"stable": int(np.argmax(col)) if col.max() > 0.5 else None, "any": int(np.argmax(col_any)),
                 "top": [int(j) for j in np.argsort(-col)[:a.top_sparse] if col[j] > 0.5]}

# --- selection null: labels permuted within select slides -------------------------------------
null_max = {c: [] for c in classes}
sel_idx = np.flatnonzero(sel)
groups = [sel_idx[slide[sel_idx] == u] for u in np.unique(slide[sel_idx].astype(str))]
for b in range(a.n_perm):
    Yp = Y.copy()
    for g in groups:
        Yp[g] = Y[rng.permutation(g)]
    ap, _ = all_aucs(sel, Yp)
    for c in classes:
        col = ap[stable, c]
        null_max[c].append(float(np.nanmax(col)) if np.isfinite(col).any() else np.nan)
    print(f"permutation {b + 1}/{a.n_perm}", flush=True)

# --- report-slide evaluation --------------------------------------------------------------------
Yr, ur, sr = Y[is_rep], unit[is_rep].astype(str), slide[is_rep].astype(str)
boot = UnitBootstrap(ur, a.n_boot, a.seed)
sae_split = None
if a.provenance:
    pv = pl.read_parquet(a.provenance)
    if "sae_split_vote" in pv.columns:     # organiser slides voted onto a TCGA slide (BraTS 2026): every patch
        m = {r: s for r, s in pv.select("row", "sae_split_vote").iter_rows() if s is not None}
    else:
        m = {r: s for r, s, ok in pv.select("row", "sae_split", "assigned").iter_rows() if ok}
    sae_split = np.array([m.get(r) for r in prow[is_rep]], dtype=object)

C = len(CLASSES)
scores = {key: np.full((int(is_rep.sum()), C), np.nan, np.float32) for key in ("concept", "sparse", "raw", "recon")}
rows_out = []
for c in classes:
    j = chosen[c]["stable"]
    y = Yr[:, c]
    row = {"class": CLASSES[c], "pos_select": int(Y[sel, c].sum()), "pos_report": int(y.sum()),
           "concept_stable": j, "concept_any": chosen[c]["any"],
           "select_auc_any": float(auc_sel[chosen[c]["any"], c])}
    if j is None:
        rows_out.append(row)
        continue
    x = dense(j, is_rep)
    scores["concept"][:, c] = x
    auc, lo, hi = auc_ci(x, y, boot)
    nm = np.array(null_max[c], float)
    row.update(select_auc=float(auc_sel[j, c]), report_auc=auc, report_ci_lo=lo, report_ci_hi=hi,
               freq_select=float(freq_sel[j]),
               perm_null_max_mean=float(np.nanmean(nm)) if len(nm) else None,
               perm_p=float((1 + np.sum(nm >= auc_sel[j, c])) / (1 + len(nm))) if len(nm) else None)
    w = []
    for u in np.unique(sr):
        mu = sr == u
        if y[mu].sum() >= a.within_min and (~y[mu]).sum() >= a.within_min:
            w.append(weighted_auc(x[mu], y[mu]))
    row.update(within_auc_mean=float(np.mean(w)) if w else None, within_auc_median=float(np.median(w)) if w else None,
               within_slides=len(w))
    cand = np.flatnonzero((freq_sel >= 0.8 * freq_sel[j]) & (freq_sel <= 1.25 * freq_sel[j]) & (nact_sel >= a.min_active))
    cand = cand[cand != j]
    if len(cand):
        pick = rng.choice(cand, min(a.n_random, len(cand)), replace=False)
        ra = np.array([weighted_auc(dense(r, is_rep), y) for r in pick])
        row.update(random_auc_mean=float(np.nanmean(ra)), random_share_ge=float(np.mean(ra >= auc)), random_n=len(pick))
    top = np.argsort(-x)[:100]
    row.update(precision_at_100=float(y[top].mean()), prevalence_report=float(y.mean()))
    if sae_split is not None:
        for name, mk in (("sae_train", sae_split == "train"), ("sae_heldout", np.isin(sae_split, ["val", "test"]))):
            ok = np.asarray(mk, bool)
            row[f"report_auc_{name}"] = weighted_auc(x[ok], y[ok]) if y[ok].sum() and (~y[ok]).sum() else None
            row[f"n_{name}"] = int(ok.sum())
    rows_out.append(row)


# --- probes: fit on select (subsample), AUC on report --------------------------------------------
def fit_score(F_sel, F_rep, ycol):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(F_sel)
    clf = LogisticRegression(max_iter=500, C=1.0).fit(sc.transform(F_sel), ycol)
    return clf.decision_function(sc.transform(F_rep))


sub = np.flatnonzero(sel)
if len(sub) > a.probe_max:
    sub = np.sort(rng.choice(sub, a.probe_max, replace=False))
sub_mask = np.zeros(n, bool)
sub_mask[sub] = True
feats = {}
for c in classes:
    tops = chosen[c]["top"]
    if tops:
        Fs = np.stack([dense(j, sub_mask) for j in tops], 1)
        Fr = np.stack([dense(j, is_rep) for j in tops], 1)
        if 0 < Y[sub, c].sum() < len(sub):
            scores["sparse"][:, c] = fit_score(Fs, Fr, Y[sub, c])
if a.emb:
    er, EX = load_embeddings(a.emb, "cls")
    loc = np.searchsorted(er, prow)
    if not np.array_equal(er[np.minimum(loc, len(er) - 1)], prow):
        sys.exit("--emb does not hold every patch of --codes")
    feats["raw"] = (np.asarray(EX[loc[sub]], np.float32), np.asarray(EX[loc[is_rep]], np.float32))
if a.sae:
    import torch
    from picasso.model import load
    s = load(a.sae, "cpu")
    W, b = s.W_dec.detach().numpy(), s.b_dec.detach().numpy()

    def recon(m):
        ii = np.flatnonzero(m)
        out = np.empty((len(ii), W.shape[1]), np.float32)
        for q in range(0, len(ii), 20000):
            r = ii[q:q + 20000]
            out[q:q + len(r)] = np.einsum("nk,nkd->nd", VAL[r], W[IDX[r]]) + b
        return out
    feats["recon"] = (recon(sub_mask), recon(is_rep))
for key, (Fs, Fr) in feats.items():
    for c in classes:
        if 0 < Y[sub, c].sum() < len(sub):
            scores[key][:, c] = fit_score(Fs, Fr, Y[sub, c])
    print(f"probe {key} done", flush=True)
for row in rows_out:
    c = CLASSES.index(row["class"])
    for key in ("sparse", "raw", "recon"):
        if np.isfinite(scores[key][:, c]).all():
            auc, lo, hi = auc_ci(scores[key][:, c], Yr[:, c], boot)
            row.update({f"{key}_auc": auc, f"{key}_ci_lo": lo, f"{key}_ci_hi": hi})

# --- NMI: top-1 concept vs class, single-label report patches -----------------------------------
nmi = None
single = Yr.sum(1) == 1
if single.sum() >= 100:
    from sklearn.metrics import normalized_mutual_info_score
    top1 = IDX[is_rep][np.arange(int(is_rep.sum())), np.argmax(VAL[is_rep], 1)]
    nmi = float(normalized_mutual_info_score(np.argmax(Yr[single], 1), top1[single]))

# --- gates and outputs ----------------------------------------------------------------------------
gates = {}
for cls in ("PN", "NC", "MP"):
    r = next((x for x in rows_out if x["class"] == cls), None)
    if not r or r.get("report_auc") is None:
        gates[cls] = {"G10": None, "G10b": None}
        continue
    raw = r.get("raw_auc")
    g10 = r["report_auc"] >= 0.85 and (raw is None or r["report_auc"] >= raw - 0.1)
    gates[cls] = {"G10": bool(g10), "G10b": (r.get("within_auc_mean") or 0) >= 0.75, "raw_probe_used": raw is not None}
pl.DataFrame(rows_out).write_csv(a.out / "align.csv")
np.savez(a.out / "selected_scores.npz", rows=prow[is_rep], units=ur, Y=Yr,
         **{k_: v for k_, v in scores.items() if np.isfinite(v).any()})
summary = {"codes": str(a.codes), "patches_select": int(sel.sum()), "patches_report": int(is_rep.sum()),
           "units": len(set(unit)), "slides": len(set(slide)), "stable_concepts": int(stable.sum()), "stability_files": [str(m) for m in a.matches],
           "classes_tested": [CLASSES[c] for c in classes], "classes_skipped": skipped, "nmi_top1_concept": nmi,
           "gates": gates, "args": {k_: str(v) for k_, v in vars(a).items()}, "seconds": time.time() - t_start}
(a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
show = [c for c in ("class", "concept_stable", "select_auc", "report_auc", "report_ci_lo", "report_ci_hi", "within_auc_mean",
                    "random_share_ge", "sparse_auc", "raw_auc", "recon_auc") if any(c in r for r in rows_out)]
with pl.Config(tbl_cols=-1, tbl_width_chars=200, float_precision=3):
    print(pl.DataFrame(rows_out).select([c for c in show if c in pl.DataFrame(rows_out).columns]))
print("gates:", json.dumps(gates))
