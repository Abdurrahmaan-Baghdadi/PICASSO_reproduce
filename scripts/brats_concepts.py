"""Stage 5 (docs/brats_path_plan.md): SAE codes of every embedded BraTS-Path patch.

For every --sae (trained SAEs, unchanged), each patch is encoded exactly as in training (top-k of the
pre-activations) and stored sparsely: idx [n, k] int32 and val [n, k] float16 (the k active concepts),
the cosine of the reconstruction to the embedding, and the rows of patches.parquet.

    python scripts/brats_concepts.py --emb $OUT/embeddings/virchow2_um0.50 \\
        --sae $OUTPUT_ROOT/sae/virchow2_cls_x32_k30_seed42/sae.pt [--sae ..._seed43/sae.pt ...] --out $OUT/concepts

Writes codes_<sae run>.npz per SAE and concepts_summary.json (explained variance and mean cosine per SAE,
next to the report's test-set values for comparison). Not for SAEs trained with normalize_input.
"""
import argparse, json, pathlib, sys, time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import load_embeddings
from picasso.model import load

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--emb", required=True, type=pathlib.Path, help="stage 2 folder of the SAE's encoder")
p.add_argument("--field", default="cls")
p.add_argument("--sae", required=True, action="append", type=pathlib.Path)
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--batch", type=int, default=8192)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

for s in a.sae:
    with s.open("rb") as fd:
        if s.suffix == ".pt" and json.loads(fd.readline()).get("normalize_input"):
            sys.exit(f"{s} was trained with normalize_input: not supported here")

rows, X = load_embeddings(a.emb, a.field)
a.out.mkdir(parents=True, exist_ok=True)
summary = {"emb": str(a.emb), "patches": int(len(rows)), "saes": {}}
for sae_path in a.sae:
    name = sae_path.parent.name
    sae = load(sae_path, a.device)
    k = sae.cfg.top_k
    if sae.cfg.d_model != X.shape[1]:
        sys.exit(f"{name} expects {sae.cfg.d_model}-d inputs, {a.emb} has {X.shape[1]}-d: wrong encoder?")
    n = len(X)
    idx = np.zeros((n, k), np.int32)
    val = np.zeros((n, k), np.float16)
    cos = np.zeros(n, np.float16)
    sse = ssx = 0.0
    sx = np.zeros(X.shape[1])
    t0 = time.time()
    for b in range(0, n, a.batch):
        x = torch.from_numpy(np.asarray(X[b:b + a.batch], np.float32)).to(a.device)
        with torch.no_grad():
            h = sae.pre_activation(x)
            v, i = h.topk(k, dim=-1)
            xh = sae.b_dec + torch.einsum("nk,nkd->nd", v, sae.W_dec[i])
        idx[b:b + len(x)] = i.cpu().numpy()
        val[b:b + len(x)] = v.cpu().numpy()
        cos[b:b + len(x)] = torch.nn.functional.cosine_similarity(x, xh, dim=-1).cpu().numpy()
        sse += float(((x - xh) ** 2).sum())
        ssx += float((x ** 2).sum())
        sx += x.double().sum(0).cpu().numpy()
    sst = ssx - (sx ** 2).sum() / max(n, 1)
    ev = float(1 - sse / sst) if sst > 0 else float("nan")
    np.savez(a.out / f"codes_{name}.npz", rows=rows, idx=idx, val=val, cos=cos, d_sae=sae.cfg.d_sae, sae=str(sae_path))
    summary["saes"][name] = {"sae": str(sae_path), "explained_variance": ev, "cos_mean": float(cos.astype(np.float32).mean()),
                             "concepts_used": int(len(np.unique(idx))), "d_sae": sae.cfg.d_sae, "seconds": time.time() - t0}
    print(f"{name}: {n:,} patches, explained variance {ev:.3f}, mean cosine {cos.astype(np.float32).mean():.3f}, "
          f"{summary['saes'][name]['concepts_used']:,} concepts used", flush=True)
(a.out / "concepts_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
