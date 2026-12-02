"""Finer concept maps for the demo: re-embed one slide with shifted tile grids (GPU, picasso env).

The SAE sees one Virchow2 embedding per 256 px tile, so a concept map is only as fine as the tile
grid. This script embeds the slide again with the grid shifted by 1/f of a tile in x and y (f^2
grids, the first one unshifted), encodes every tile with the SAE, and writes the codes. Every tile is
an ordinary full tile, so the SAE sees the kind of input it was trained on. The demo then estimates a
value per (tile / f)-sized cell from the f^2 tiles that cover it (concept_core.fine_map: their mean,
or a deconvolution), and checks the estimate against a shifted grid it left out (heldout_check).

    python demo/embed_shifted.py --sae <OUTPUT_ROOT>/sae/virchow2_cls_x32_k30_seed42/sae.pt \\
        --features <TRIDENT>/features_virchow2/<slide>.h5 --slide <slide file> --out <dir> [--frac 4]

Writes to --out (copy both into the demo data folder):
  shifted_codes.npz   frac, tile_l0, offsets [f^2, 2], coords [m, 2] (level-0 px), idx/val [m, k]
  shifted_emb.npy     with --save-emb: the class token of every shifted tile [m, d] float16, so the
                      demo can use each concept's score before the top-k selection (about 0.8 GB
                      for an 18,800-tile slide at f = 4)
  shifted_info.json   check of the unshifted grid against the TRIDENT features (cosine of the
                      embeddings, overlap of the SAE's top-k sets), timing, git commit, arguments
Use public slides only for a demo that is shown (e.g. TCGA, open access).
"""
import argparse, json, pathlib, subprocess, sys, time

import h5py
import numpy as np
import polars as pl
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from picasso.embed import VIRCHOW2, SlideTiles, build_model  # noqa: E402
from picasso.model import load  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--sae", required=True, type=pathlib.Path)
p.add_argument("--features", required=True, type=pathlib.Path,
               help="TRIDENT features_virchow2/<slide>.h5: the tile grid, and the reference for the check")
p.add_argument("--slide", required=True, type=pathlib.Path)
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--frac", type=int, default=4, help="shift step = tile / frac; frac^2 grids (2 -> 4, 4 -> 16)")
p.add_argument("--tile-l0", type=int, default=None, help="default: from the TRIDENT patches .h5, else 512")
p.add_argument("--batch-size", type=int, default=256)
p.add_argument("--workers", type=int, default=16)
p.add_argument("--device", default="cuda")
p.add_argument("--limit", type=int, default=None, help="only the first N tiles of the grid (for a quick test)")
p.add_argument("--save-emb", action="store_true", help="also write shifted_emb.npy (every tile's class token, float16)")
a = p.parse_args()
t0 = time.time()

with h5py.File(a.features, "r") as f:
    coords = f["coords"][: a.limit].astype(np.int64)
    ref = f["features"][: a.limit]
tile = a.tile_l0
if tile is None:
    patches = a.features.parents[1] / "patches" / f"{a.features.stem}_patches.h5"
    tile = 512
    if patches.exists():
        with h5py.File(patches, "r") as f:
            tile = int(f["coords"].attrs["patch_size_level0"])
assert tile % a.frac == 0, f"tile {tile} is not divisible by --frac {a.frac}"
step = tile // a.frac
offsets = np.array([(dx, dy) for dy in range(0, tile, step) for dx in range(0, tile, step)], dtype=np.int64)
grid = np.concatenate([coords + o for o in offsets])          # first block = the unshifted grid
n = len(coords)
print(f"{n:,} tiles x {len(offsets)} grids = {len(grid):,} tiles to embed (tile {tile} px level 0, step {step})")

sae = load(a.sae, a.device)
d, k = sae.cfg.d_model, sae.cfg.top_k
model, mean, std, _ = build_model(VIRCHOW2, a.device)
dtype = torch.float16 if a.device.startswith("cuda") else torch.float32
tiles = pl.DataFrame({"x": grid[:, 0], "y": grid[:, 1], "tile_l0": np.full(len(grid), tile)})
loader = torch.utils.data.DataLoader(SlideTiles(str(a.slide), tiles, 256, 224), batch_size=a.batch_size,
                                     num_workers=a.workers, pin_memory=a.device.startswith("cuda"))
idx = np.empty((len(grid), k), np.int32)
val = np.empty((len(grid), k), np.float32)
cls0 = np.empty((n, d), np.float32)                          # unshifted embeddings, for the check
emb = None
if a.save_emb:
    a.out.mkdir(parents=True, exist_ok=True)
    emb = np.lib.format.open_memmap(a.out / "shifted_emb.npy", mode="w+", dtype=np.float16, shape=(len(grid), d))
t1 = time.time()
with torch.inference_mode():
    for b, (pixels, _, i) in enumerate(loader):
        x = pixels.to(a.device, non_blocking=True).to(dtype).div_(255).sub_(mean.to(dtype)).div_(std.to(dtype))
        with torch.autocast(device_type="cuda", dtype=dtype, enabled=a.device.startswith("cuda")):
            cls = model(x)[:, 0].float()
        h = sae.pre_activation(cls)
        v, j = h.topk(k, dim=-1)                              # as demo/prepare.py: sorted, no clamping
        i = i.numpy()
        idx[i], val[i] = j.cpu().numpy(), v.cpu().numpy()
        if emb is not None:
            emb[i] = cls.cpu().numpy().astype(np.float16)
        first = i < n
        if first.any():
            cls0[i[first]] = cls[torch.from_numpy(first).to(cls.device)].cpu().numpy()
        if b % 50 == 0:
            done = min((b + 1) * a.batch_size, len(grid))
            print(f"  {done:,}/{len(grid):,} tiles, {done / (time.time() - t1):.0f} tiles/s", flush=True)
t_embed = time.time() - t1

# Check: does this embedding reproduce TRIDENT's (the features the demo's codes come from)?
r = ref[:, :d].astype(np.float32) if ref.shape[1] >= d else ref.astype(np.float32)
cos = (cls0 * r).sum(1) / (np.linalg.norm(cls0, axis=1) * np.linalg.norm(r, axis=1))
with torch.inference_mode():
    hr = sae.pre_activation(torch.from_numpy(r).to(a.device))
    jr = hr.topk(k, dim=-1).indices.cpu().numpy()
overlap = np.array([len(set(x) & set(y)) / k for x, y in zip(idx[:n], jr)])

a.out.mkdir(parents=True, exist_ok=True)
if emb is not None:
    emb.flush()
np.savez(a.out / "shifted_codes.npz", frac=a.frac, tile_l0=tile, offsets=offsets, coords=grid, idx=idx, val=val)
try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
except OSError:
    commit = ""
info = {"git_commit": commit, "argv": sys.argv, "slide": str(a.slide), "features": str(a.features),
        "sae": str(a.sae), "frac": a.frac, "tile_l0": tile, "n_tiles": n, "n_embedded": int(len(grid)),
        "check_cosine_vs_trident": {"mean": float(cos.mean()), "p5": float(np.percentile(cos, 5)),
                                    "min": float(cos.min())},
        "check_topk_overlap_vs_trident": {"mean": float(overlap.mean()), "p5": float(np.percentile(overlap, 5))},
        "seconds_embedding": round(t_embed, 1), "tiles_per_s": round(len(grid) / max(t_embed, 1e-6), 1),
        "seconds_total": round(time.time() - t0, 1)}
(a.out / "shifted_info.json").write_text(json.dumps(info, indent=2) + "\n")
print(f"check vs TRIDENT (unshifted grid): cosine mean {cos.mean():.4f} (p5 {np.percentile(cos, 5):.4f}), "
      f"top-{k} overlap {overlap.mean():.2f}")
print(f"wrote {a.out}/shifted_codes.npz and shifted_info.json ({info['seconds_total']:.0f} s)")
