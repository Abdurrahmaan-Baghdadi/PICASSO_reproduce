"""Per-slide SAE concept summaries from tile embeddings (docs/dbta_tumour_vs_control.md, step 3).

For every slide of the manifest with ``<embeddings-dir>/<slide_id>.cls.npy`` (picasso.embed) and every
SAE given, the tiles are encoded (top-k, as in training) and summarised:

  prevalence [slides, d_sae]  share of the slide's tiles where the concept is active (in the top k)
  mean_act   [slides, d_sae]  the concept's mean activation over all the slide's tiles (0 where off)
  mean_cls   [slides, d]      mean class token (the raw-embedding baseline for classifiers)
  n_tiles, sse, ssx, sx       tile count, reconstruction error sum, sum of |x|^2, sum of x per slide:
                              enough to compute explained variance for any subset of slides
  cos_mean                    mean cosine of reconstruction and embedding per slide

    python scripts/slide_concepts.py --manifest <manifest.csv> --embeddings-dir <dir> \\
        --sae <OUTPUT_ROOT>/sae/virchow2_cls_x32_k30_seed42/sae.pt [--sae <seed43> ...] --out-dir <dir>

Writes ``slide_concepts_<sae run>.npz`` per SAE and ``slide_concepts_summary.json`` (explained
variance over all tiles, per SAE; gate G2). Not for SAEs trained with normalize_input.
"""
import argparse, json, pathlib, sys, time

import numpy as np
import polars as pl
import torch

from picasso.model import load

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--manifest", required=True, type=pathlib.Path)
p.add_argument("--embeddings-dir", required=True, type=pathlib.Path)
p.add_argument("--sae", required=True, action="append", type=pathlib.Path, help="sae.pt; repeat for seeds")
p.add_argument("--out-dir", required=True, type=pathlib.Path)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--batch", type=int, default=8192)
a = p.parse_args()

for s in a.sae:
    if s.suffix == ".pt":
        with s.open("rb") as fd:
            if json.loads(fd.readline()).get("normalize_input"):
                sys.exit(f"{s} was trained with normalize_input: it needs the store's mean/std, not supported here")

man = pl.read_csv(a.manifest, infer_schema_length=0)
ids = [sid for sid in man["slide_id"] if (a.embeddings_dir / f"{sid}.cls.npy").exists()]
print(f"{len(ids):,} of {len(man):,} manifest slides have embeddings in {a.embeddings_dir}")
if not ids:
    sys.exit("nothing to do")
a.out_dir.mkdir(parents=True, exist_ok=True)
summary = {"n_slides": len(ids), "n_slides_manifest": len(man), "saes": {}}

for sae_path in a.sae:
    name = sae_path.parent.name
    sae = load(sae_path, a.device)
    d_sae, d = sae.cfg.d_sae, sae.cfg.d_model
    S = len(ids)
    prev = np.zeros((S, d_sae), np.float16)
    mact = np.zeros((S, d_sae), np.float16)
    mcls = np.zeros((S, d), np.float32)
    n_t = np.zeros(S, np.int64)
    sse, ssx, cos_mean = np.zeros(S), np.zeros(S), np.zeros(S)
    sx = np.zeros((S, d))
    t0 = time.time()
    for j, sid in enumerate(ids):
        x_all = np.load(a.embeddings_dir / f"{sid}.cls.npy", mmap_mode="r")
        n = len(x_all)
        cnt = torch.zeros(d_sae, dtype=torch.float64, device=a.device)
        tot = torch.zeros(d_sae, dtype=torch.float64, device=a.device)
        cos_sum = 0.0
        for b in range(0, n, a.batch):
            x = torch.from_numpy(np.asarray(x_all[b:b + a.batch], np.float32)).to(a.device)
            with torch.no_grad():
                h = sae.pre_activation(x)
                val, idx = h.topk(sae.cfg.top_k, dim=-1)
                f = torch.zeros_like(h).scatter(-1, idx, val)
                xh = sae.decode(f)[:, 0]
            cnt.index_add_(0, idx.flatten(), torch.ones(idx.numel(), dtype=torch.float64, device=a.device))
            tot.index_add_(0, idx.flatten(), val.flatten().double())
            sse[j] += float(((x - xh) ** 2).sum())
            ssx[j] += float((x ** 2).sum())
            sx[j] += x.double().sum(0).cpu().numpy()
            cos_sum += float(torch.nn.functional.cosine_similarity(x, xh, dim=-1).sum())
        n_t[j] = n
        if n:
            prev[j] = (cnt / n).float().cpu().numpy()
            mact[j] = (tot / n).float().cpu().numpy()
            mcls[j] = sx[j] / n
            cos_mean[j] = cos_sum / n
        if (j + 1) % 200 == 0 or j + 1 == S:
            print(f"{name}: {j + 1:,}/{S:,} slides, {n_t[:j + 1].sum():,} tiles, {time.time() - t0:.0f} s", flush=True)
    N = n_t.sum()
    sst = ssx.sum() - (sx.sum(0) ** 2).sum() / max(N, 1)        # total sum of squares around the mean tile
    ev = float(1 - sse.sum() / sst) if sst > 0 else float("nan")
    out = a.out_dir / f"slide_concepts_{name}.npz"
    np.savez_compressed(out, slide_ids=np.array(ids), prevalence=prev, mean_act=mact, mean_cls=mcls,
                        n_tiles=n_t, sse=sse, ssx=ssx, sx=sx, cos_mean=cos_mean, sae=str(sae_path))
    summary["saes"][name] = {"path": str(sae_path), "tiles": int(N), "explained_variance": ev,
                             "cos_mean": float((cos_mean * n_t).sum() / max(N, 1)),
                             "concepts_active_anywhere": int((prev > 0).any(0).sum()), "seconds": time.time() - t0}
    print(f"{name}: explained variance {ev:.3f} over {N:,} tiles -> {out}")

(a.out_dir / "slide_concepts_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
