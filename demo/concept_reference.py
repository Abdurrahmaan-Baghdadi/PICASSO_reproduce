"""Per-concept reference values for the demo's colour scale, from SAE codes of held-out test tiles.

The demo colours a tile by its activation divided by a fixed reference: the 99th percentile of the
concept's activation on the test tiles where it is active. A slide-relative scale (the slide's own
99th percentile) would make a concept that is weak on this slide look as strong as anywhere else.

Input: the ``cache.npz`` of scripts/concept_tiles.py (top-k codes of the same random test tiles for
each SAE; names, rows, idx<j>, val<j>, d<j>). No GPU, no torch.

    python demo/concept_reference.py --cache outputs_tacc/concepts_sae_brain/cache.npz \\
        --sae-name virchow2_cls_x32_k30_seed42 --out <demo data folder>/concept_ref.npz

Writes concept_ref.npz:
  p99_on   [d_sae]  99th percentile of the activation over test tiles where the concept is active
                    (NaN when it is active on fewer than ``--min-on`` tiles)
  p50_on   [d_sae]  median activation where active (NaN as above)
  freq     [d_sae]  share of the test tiles on which the concept is active (in the tile's top k)
  n_on     [d_sae]  number of those tiles
  n_tiles, sae_name, source, min_on
"""
import argparse, pathlib

import numpy as np

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--cache", required=True, type=pathlib.Path)
p.add_argument("--sae-name", required=True)
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--min-on", type=int, default=20, help="fewest active tiles for a percentile (else NaN)")
a = p.parse_args()

z = np.load(a.cache)
names = [str(n) for n in z["names"]]
if a.sae_name not in names:
    raise SystemExit(f"{a.sae_name} not in {a.cache} (has {names})")
j = names.index(a.sae_name)
idx, val, d = z[f"idx{j}"], z[f"val{j}"].astype(np.float32), int(z[f"d{j}"])
n = len(idx)

order = np.argsort(idx.ravel(), kind="stable")
cid, v = idx.ravel()[order], val.ravel()[order]
n_on = np.bincount(cid, minlength=d)
starts = np.concatenate([[0], np.cumsum(n_on)[:-1]])
p99, p50 = np.full(d, np.nan, np.float32), np.full(d, np.nan, np.float32)
for c in np.flatnonzero(n_on >= a.min_on):
    s = v[starts[c]:starts[c] + n_on[c]]
    p99[c], p50[c] = np.percentile(s, 99), np.median(s)

a.out.parent.mkdir(parents=True, exist_ok=True)
np.savez(a.out, p99_on=p99, p50_on=p50, freq=(n_on / n).astype(np.float32), n_on=n_on.astype(np.int64),
         n_tiles=n, sae_name=a.sae_name, source=str(a.cache), min_on=a.min_on)
print(f"{a.sae_name}: {n:,} test tiles, {int((n_on > 0).sum()):,} concepts active, "
      f"{int((n_on >= a.min_on).sum()):,} with a reference; wrote {a.out}")
