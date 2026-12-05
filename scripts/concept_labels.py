"""Which SAE concepts go with which slide labels? (docs/dbta_tumour_vs_control.md, step 4)

Input: slide summaries from scripts/slide_concepts.py and a manifest with ``group`` (control /
tumour), ``project`` (diagnosis) and ``patient``. Contrasts:
  tumour_vs_control                 every tumour slide vs every control slide (positive = tumour)
  dx:<diagnosis>                    one diagnosis vs all other tumour slides, for diagnoses with at
                                    least --min-class slides (--no-diagnoses skips these)

For every concept active on at least --min-slides slides of the contrast, using its slide prevalence
(share of tiles where active): AUC (> 0.5: more prevalent in the positive group), two-sided
Mann-Whitney p (normal approximation, tie-corrected), Benjamini-Hochberg q over the concepts tested;
a label-permutation null (--n-perm shuffles; hits found with shuffled labels); for the top concepts a
bootstrap 95% CI of the AUC resampling patients within each group; with --other/--matches, the AUC of
the best-matching concept in other SAE seeds (same sign = consistent). Hit: q < --hit-q and AUC >=
--hit-auc or <= 1 - --hit-auc, and, where seeds are given, the same direction in every other seed.

Slide classifiers (patient-grouped, stratified 5-fold CV, logistic regression): mean class token vs
concept prevalence, AUC per contrast; for tumour_vs_control also the AUC with shuffled labels
(--classifier-null runs), since with few control slides chance alone moves the AUC a lot.

    python scripts/concept_labels.py --manifest <manifest.csv> \\
        --slide-concepts <dir>/slide_concepts_virchow2_cls_x32_k30_seed42.npz \\
        [--other <dir>/slide_concepts_..._seed43.npz --matches <compare>/matches_<seed42>__<seed43>.parquet ...] \\
        --out-dir <dir>/labels_virchow2_cls_x32_k30_seed42

Writes associations_<contrast>.csv (top --keep concepts by |AUC - 0.5| plus every hit),
classifier.csv, summary.json and run_info.json.
"""
import argparse, json, pathlib, re, subprocess, sys, time

import numpy as np
import polars as pl
from scipy import stats

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--manifest", required=True, type=pathlib.Path)
p.add_argument("--slide-concepts", required=True, type=pathlib.Path)
p.add_argument("--other", action="append", default=[], type=pathlib.Path, help="slide_concepts npz of another seed")
p.add_argument("--matches", action="append", default=[], type=pathlib.Path,
               help="matches parquet (concept_a = this SAE, best_b = the --other SAE, corr), one per --other")
p.add_argument("--out-dir", required=True, type=pathlib.Path)
p.add_argument("--min-slides", type=int, default=5, help="concepts active on fewer slides are not tested")
p.add_argument("--min-class", type=int, default=30, help="diagnoses with fewer slides get no dx: contrast")
p.add_argument("--no-diagnoses", action="store_true")
p.add_argument("--n-perm", type=int, default=200)
p.add_argument("--n-boot", type=int, default=1000)
p.add_argument("--top", type=int, default=50, help="concepts per contrast that get a bootstrap CI")
p.add_argument("--keep", type=int, default=500, help="rows per contrast in the CSV (plus every hit)")
p.add_argument("--hit-q", type=float, default=0.01)
p.add_argument("--hit-auc", type=float, default=0.80)
p.add_argument("--no-classifier", action="store_true")
p.add_argument("--classifier-null", type=int, default=20,
               help="label shuffles for the tumour_vs_control classifier: its AUC under no signal (mean, sd)")
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()
if len(a.other) != len(a.matches):
    sys.exit("give one --matches per --other")
rng = np.random.default_rng(a.seed)
t0 = time.time()


def load_sc(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


sc = load_sc(a.slide_concepts)
man = pl.read_csv(a.manifest, infer_schema_length=0)
for col in ("slide_id", "group", "project"):
    if col not in man.columns:
        sys.exit(f"manifest needs a {col!r} column")
if "patient" not in man.columns:
    man = man.with_columns(pl.col("slide_id").alias("patient"))
info = {r["slide_id"]: r for r in man.iter_rows(named=True)}
ids = [str(s) for s in sc["slide_ids"]]
keep = np.array([s in info and int(n) > 0 for s, n in zip(ids, sc["n_tiles"])])
ids = [s for s, k in zip(ids, keep) if k]
P = sc["prevalence"][keep].astype(np.float32)               # [slides, d_sae]
group = np.array([info[s]["group"] for s in ids])
dx = np.array([info[s]["project"] for s in ids])
patient = np.array([info[s]["patient"] or s for s in ids])
print(f"{len(ids):,} slides ({(group == 'control').sum()} control, {(group == 'tumour').sum()} tumour), "
      f"{P.shape[1]:,} concepts")

others = []
for path, mpath in zip(a.other, a.matches):
    o = load_sc(path)
    pos = {s: i for i, s in enumerate(map(str, o["slide_ids"]))}
    rows = np.array([pos.get(s, -1) for s in ids])
    if (rows < 0).any():
        sys.exit(f"{path} lacks {(rows < 0).sum()} of the slides")
    m = pl.read_parquet(mpath)
    best = np.full(P.shape[1], -1)
    corr = np.full(P.shape[1], np.nan)
    best[m["concept_a"].to_numpy()] = m["best_b"].to_numpy()
    corr[m["concept_a"].to_numpy()] = m["corr"].to_numpy()
    others.append({"name": path.stem.removeprefix("slide_concepts_"), "P": o["prevalence"][rows].astype(np.float32),
                   "best": best, "corr": corr})


# --- statistics --------------------------------------------------------------------------------
def rank_stats(X, y):
    """AUC and tie-corrected two-sided Mann-Whitney p for every column of X; y boolean (positives)."""
    n1, n0 = int(y.sum()), int((~y).sum())
    N = n1 + n0
    R = stats.rankdata(X, axis=0)
    U = R[y].sum(0) - n1 * (n1 + 1) / 2
    auc = U / (n1 * n0)
    ties = np.array([((c := np.unique(col, return_counts=True)[1]) ** 3 - c).sum() for col in X.T], float)
    var = n1 * n0 / 12 * ((N + 1) - ties / (N * (N - 1)))
    z = (U - n1 * n0 / 2) / np.sqrt(np.maximum(var, 1e-12))
    return auc, 2 * stats.norm.sf(np.abs(z)), R, var


def bh(pv):
    m = len(pv)
    order = np.argsort(pv)
    q = pv[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1)
    return out


def auc_of(x, y):
    n1, n0 = int(y.sum()), int((~y).sum())
    r = stats.rankdata(x)
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_ci(x, y, pat, n):
    """95% CI of the AUC, resampling patients within each group."""
    out = []
    groups = [np.unique(pat[y]), np.unique(pat[~y])]
    by_pat = {q: np.flatnonzero(pat == q) for q in np.unique(pat)}
    for _ in range(n):
        idx = np.concatenate([by_pat[q] for g in groups for q in rng.choice(g, len(g))])
        yy = y[idx]
        if 0 < yy.sum() < len(yy):
            out.append(auc_of(x[idx], yy))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (np.nan, np.nan)


def is_hit(auc, q):
    return (q < a.hit_q) & ((auc >= a.hit_auc) | (auc <= 1 - a.hit_auc))


contrasts = [("tumour_vs_control", np.ones(len(ids), bool), group == "tumour")]
if not a.no_diagnoses:
    tum = group == "tumour"
    for d_, n in zip(*np.unique(dx[tum], return_counts=True)):
        if n >= a.min_class and n < tum.sum():
            contrasts.append((f"dx:{d_}", tum, dx == d_))

a.out_dir.mkdir(parents=True, exist_ok=True)
summary = {"slides": len(ids), "concepts": int(P.shape[1]), "contrasts": {}}
for name, sel, ypos in contrasts:
    y = ypos[sel]
    if y.sum() == 0 or (~y).sum() == 0:
        print(f"{name}: skipped (one group is empty)")
        continue
    X = P[sel]
    tested = np.flatnonzero((X > 0).sum(0) >= a.min_slides)
    auc, pv, R, var = rank_stats(X[:, tested], y)
    q = bh(pv)
    hit = is_hit(auc, q)
    # permutation null: shuffled labels, same group sizes
    n1, n0 = int(y.sum()), int((~y).sum())
    null_hits = []
    for _ in range(a.n_perm):
        yp = rng.permutation(y)
        U = R[yp].sum(0) - n1 * (n1 + 1) / 2
        auc_p = U / (n1 * n0)
        pv_p = 2 * stats.norm.sf(np.abs((U - n1 * n0 / 2) / np.sqrt(np.maximum(var, 1e-12))))
        null_hits.append(int(is_hit(auc_p, bh(pv_p)).sum()))
    # seed concordance
    seed_auc = {}
    for o in others:
        b = o["best"][tested]
        oa = np.full(len(tested), np.nan)
        ok = b >= 0
        if ok.any():
            oa[ok] = rank_stats(o["P"][sel][:, b[ok]], y)[0]
        seed_auc[o["name"]] = (oa, o["corr"][tested])
        same = np.sign(oa - 0.5) == np.sign(auc - 0.5)
        hit &= same
    order = np.argsort(-np.abs(auc - 0.5))
    rows = sorted(set(order[:a.keep].tolist()) | set(np.flatnonzero(hit).tolist()), key=lambda i: -abs(auc[i] - 0.5))
    ci = {i: boot_ci(X[:, tested[i]], y, patient[sel], a.n_boot) for i in rows[:a.top]}   # the table's top rows
    table = {
        "concept": tested[rows], "auc": auc[rows], "p": pv[rows], "q": q[rows], "hit": hit[rows],
        "ci_lo": [ci.get(i, (np.nan, np.nan))[0] for i in rows], "ci_hi": [ci.get(i, (np.nan, np.nan))[1] for i in rows],
        "slides_active_pos": (X[y][:, tested[rows]] > 0).sum(0), "slides_active_neg": (X[~y][:, tested[rows]] > 0).sum(0),
        "prevalence_pos_mean": X[y][:, tested[rows]].mean(0), "prevalence_neg_mean": X[~y][:, tested[rows]].mean(0),
    }
    for oname, (oa, oc) in seed_auc.items():
        table[f"auc_{oname}"] = oa[rows]
        table[f"match_r_{oname}"] = oc[rows]
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    pl.DataFrame(table).write_csv(a.out_dir / f"associations_{safe}.csv")
    summary["contrasts"][name] = {"n_pos": n1, "n_neg": n0, "n_patients": int(len(np.unique(patient[sel]))),
                                  "concepts_tested": int(len(tested)), "hits": int(hit.sum()),
                                  "null_hits_mean": float(np.mean(null_hits)) if null_hits else None,
                                  "null_hits_max": int(np.max(null_hits)) if null_hits else None,
                                  "hits_vs_null": (float(hit.sum() / max(np.mean(null_hits), 1e-9))
                                                   if null_hits and hit.sum() else None)}
    print(f"{name}: {n1} vs {n0} slides, {len(tested):,} concepts tested, {int(hit.sum())} hits "
          f"(shuffled labels: mean {np.mean(null_hits) if null_hits else float('nan'):.1f})", flush=True)

# --- classifiers -------------------------------------------------------------------------------
if not a.no_classifier:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    feats = {"mean_cls": sc["mean_cls"][keep].astype(np.float32),
             "concept_prevalence": np.sqrt(P[:, (P > 0).sum(0) >= a.min_slides])}
    rows = []
    for name, sel, ypos in contrasts[:1] + ([] if a.no_diagnoses else contrasts[1:]):
        y = ypos[sel].astype(int)
        k = min(5, int(min(y.sum(), (1 - y).sum())), len(np.unique(patient[sel])))
        if k < 2:
            continue
        def cv_auc(F, yy):
            prob = np.zeros(len(yy))
            for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=a.seed).split(F, yy, patient[sel]):
                clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.1, class_weight="balanced"))
                prob[te] = clf.fit(F[tr], yy[tr]).predict_proba(F[te])[:, 1]
            return float(roc_auc_score(yy, prob))

        for fname, F in feats.items():
            row = {"contrast": name, "features": fname, "n_features": F.shape[1], "folds": k, "auc": cv_auc(F[sel], y)}
            if name == "tumour_vs_control" and a.classifier_null:
                # labels shuffled between patients (patients keep one label), same group sizes
                pats = patient[sel]
                null = []
                for _ in range(a.classifier_null):
                    up, inv = np.unique(pats, return_inverse=True)
                    lab = np.zeros(len(up), int)
                    lab[rng.choice(len(up), len(np.unique(pats[y == 1])), replace=False)] = 1
                    null.append(cv_auc(F[sel], lab[inv]))
                row |= {"null_auc_mean": float(np.mean(null)), "null_auc_sd": float(np.std(null)), "null_runs": len(null)}
            rows.append(row)
            extra = (f" (shuffled labels: {row['null_auc_mean']:.3f} ± {row['null_auc_sd']:.3f})"
                     if "null_auc_mean" in row else "")
            print(f"classifier {name} {fname}: AUC {row['auc']:.3f}{extra}", flush=True)
    if rows:
        pl.DataFrame(rows).write_csv(a.out_dir / "classifier.csv")
        summary["classifier"] = rows

(a.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
except OSError:
    commit = ""
(a.out_dir / "run_info.json").write_text(json.dumps({"argv": sys.argv, "git_commit": commit, "seconds": time.time() - t0,
                                                     "private_outputs": True}, indent=2) + "\n")
print(f"wrote {a.out_dir} ({time.time() - t0:.0f} s)")
