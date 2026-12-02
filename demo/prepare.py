"""Prepare the concept demo: encode every tile of one slide with a trained SAE, once.

Run with the picasso environment (it has torch and h5py):

    python demo/prepare.py --sae outputs_tacc/sae/virchow2_cls_x32_k30_seed42/sae.pt \\
        --features <TRIDENT>/20x_256px_0px_overlap/features_virchow2/<slide>.h5 \\
        --slide <slide>.svs --out <demo data folder>

Writes to --out:
  sae_weights.npz   W_enc, b_enc, W_dec, b_dec as float32 NumPy arrays (the demo needs no torch)
  codes.npz         coords [n, 2] (level-0 px), idx/val [n, k] (top-k concepts of each tile),
                    x [n, d] float16 (the embeddings, so the notebook can encode a tile live)
  meta.json         slide path, tile size in level-0 px, SAE name and shape
Only public slides should go into a demo meant to be shown (e.g. TCGA, open access).
"""
import argparse, json, pathlib, sys

import h5py
import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from picasso.model import load  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--sae", required=True, type=pathlib.Path)
p.add_argument("--features", required=True, type=pathlib.Path, help="TRIDENT features_<encoder>/<slide>.h5")
p.add_argument("--slide", required=True, type=pathlib.Path, help="the slide file (OpenSlide), for the tile images")
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--tile-l0", type=int, default=None,
               help="tile size in level-0 px (default: read from the TRIDENT patches .h5, else 512)")
a = p.parse_args()

sae = load(a.sae)
d = sae.cfg.d_model
with h5py.File(a.features, "r") as f:
    coords = f["coords"][:]
    feats = f["features"][:]
if feats.shape[1] == 2 * d:            # TRIDENT Virchow2 = [CLS, mean patch]: keep CLS, as in training
    feats = feats[:, :d]
assert feats.shape[1] == d, f"features have {feats.shape[1]} dims, the SAE expects {d}"

tile = a.tile_l0
if tile is None:
    patches = a.features.parents[1] / "patches" / f"{a.features.stem}_patches.h5"
    tile = 512
    if patches.exists():
        with h5py.File(patches, "r") as f:
            tile = int(f["coords"].attrs["patch_size_level0"])

with torch.no_grad():
    x = torch.from_numpy(feats).float()
    idx, val = [], []
    for i in range(0, len(x), 4096):
        h = sae.pre_activation(x[i:i + 4096])
        v, j = h.topk(sae.cfg.top_k, dim=-1)              # sorted: strongest concept first
        idx.append(j.numpy()); val.append(v.numpy())       # as TopKSAE.encode: no clamping
idx, val = np.concatenate(idx).astype(np.int32), np.concatenate(val).astype(np.float32)

a.out.mkdir(parents=True, exist_ok=True)
sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in sae.state_dict().items()}
np.savez(a.out / "sae_weights.npz", **sd)
np.savez(a.out / "codes.npz", coords=coords.astype(np.int64), idx=idx, val=val, x=feats.astype(np.float16))
meta = {"slide": str(a.slide.resolve()), "slide_id": a.features.stem, "tile_l0": tile,
        "sae": str(a.sae), "d_model": d, "d_sae": sae.cfg.d_sae, "top_k": sae.cfg.top_k,
        "weights": {k: list(v.shape) for k, v in sd.items()}}
(a.out / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"{len(coords):,} tiles, SAE {d} -> {sae.cfg.d_sae} (k = {sae.cfg.top_k}); wrote {a.out}")
