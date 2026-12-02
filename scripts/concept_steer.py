"""Raise or remove SAE concepts in tile embeddings and look at the result with Emb2Img (GPU).

Two tests per concept, as in PICASSO (raise a concept with the others held fixed; remove a concept by
setting it to zero), each generated from the same initial noise per tile so only the condition differs:

  raise   tiles where the concept is OFF. Condition = CLS + s * W_dec[c] for s = 0 and multiples of
          the concept's typical activation (``--levels``, times ``ref``: the 99th percentile of the
          concept's activation where it is on, on held-out test tiles with ``--codes-cache``, else on
          the tile pool). W_dec rows have unit norm, so s is on the same scale as the activation.
  remove  tiles where the concept fires MOST. Conditions: the CLS; the SAE reconstruction (control:
          what the SAE keeps); the reconstruction with the concept set to 0 (PICASSO's removal); and the
          CLS minus the concept's part, a * W_dec[c] (keeps what the SAE does not explain).

Every generated tile is embedded again with Virchow2 and encoded with the SAE, so each condition gets
numbers, not just pictures: the concept's pre-activation in the condition (what was asked for) and in
the generated tile (what came out), whether it is in the generated tile's top k,
the cosine to the tile's own CLS, and three pixel measures (dark-blue nuclei share, red share, glass
share). Use "concept went up / down against s = 0 / the reconstruction control", not absolute values:
Emb2Img does not reproduce a tile exactly (see its closed-loop evaluation).

Tile sources:
  --slide + --features   one slide and its TRIDENT features .h5 (coords + Virchow2 features). A public
                         slide (TCGA) does not make the generated images shareable: they come from the
                         Emb2Img model, which in this project is trained on controlled-access CCDI tiles.
  --pairs                the Emb2Img test pairs (test_emb.npy, test_tiles.npy). For this project those
                         are CCDI tiles: the outputs are controlled-access data, keep them private.
  --test-pool            the held-out test tiles of ``--codes-cache`` (the concept job's cache.npz:
                         200,000 random test tiles with this SAE's top-k codes), read from their slide
                         files through ``--data-root`` (store index, tiles/, slides_summary paths). Rare
                         concepts get enough tiles here; remove tiles are spread over slides
                         (``--per-slide``). CCDI tiles: keep private.

``--codes-cache`` also fixes the raise strengths: ref = the concept's 99th-percentile activation on
those test tiles, the same reference as the demo's colour scale, so strengths are comparable between
runs and tile sources.

    python scripts/concept_steer.py --emb2img <ema> --sae <sae.pt> --out <dir> --concepts <id>,<id> \\
        (--slide <file> --features <slide>.h5 | --pairs <PAIRS_DIR>) [--mode raise|remove|both]

Writes per concept raise_<c>.jpg / remove_<c>.jpg (rows = tiles; first column the real tile) and
summary.json (per condition means and per tile values), and run_info.json (git commit, arguments,
whether the outputs are private). ``--dry-run`` replaces Emb2Img by "return the real tile" to test the
rest of the pipeline without the diffusion model.
"""
import argparse, json, pathlib, subprocess, sys, time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from picasso.embed import VIRCHOW2, build_model  # noqa: E402
from picasso.model import load as load_sae  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--emb2img", type=pathlib.Path, help="Emb2Img EMA checkpoint folder (not needed with --dry-run)")
p.add_argument("--sae", required=True, type=pathlib.Path)
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--concepts", required=True, help="comma-separated concept ids")
p.add_argument("--slide", type=pathlib.Path)
p.add_argument("--features", type=pathlib.Path, help="TRIDENT features_virchow2/<slide>.h5 of --slide")
p.add_argument("--tile-l0", type=int, default=None, help="tile size at level 0 (default: TRIDENT patches .h5, else 512)")
p.add_argument("--pairs", type=pathlib.Path, help="Emb2Img pairs folder with test_emb.npy and test_tiles.npy")
p.add_argument("--codes-cache", type=pathlib.Path, help="concept job cache.npz (test-tile codes): ref strengths, --test-pool")
p.add_argument("--test-pool", action="store_true", help="tiles from the --codes-cache test tiles (needs --data-root)")
p.add_argument("--data-root", type=pathlib.Path, help="DATA_ROOT with store/, tiles/ (for --test-pool)")
p.add_argument("--store", default="virchow2", help="store of the SAE's embeddings (for --test-pool)")
p.add_argument("--per-slide", type=int, default=2, help="--test-pool: at most this many remove tiles per slide")
p.add_argument("--mode", default="both", choices=["raise", "remove", "both"])
p.add_argument("--levels", default="0,0.5,1,2,4", help="raise strengths as multiples of the concept's ref activation")
p.add_argument("--n-tiles", type=int, default=16)
p.add_argument("--guidance", type=float, default=4.5)
p.add_argument("--steps", type=int, default=100)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--device", default="cuda")
p.add_argument("--dry-run", action="store_true", help="no diffusion: 'generated' = the real tile (pipeline test)")
p.add_argument("--sd-model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
p.add_argument("--vae", default="stabilityai/sd-vae-ft-mse")
a = p.parse_args()
if sum([a.pairs is not None, a.slide is not None, a.test_pool]) != 1:
    p.error("give exactly one tile source: --pairs, --slide (with --features) or --test-pool")
if a.test_pool and (a.codes_cache is None or a.data_root is None):
    p.error("--test-pool needs --codes-cache and --data-root")
if a.slide is not None and a.features is None:
    p.error("--slide needs --features")
if not a.dry_run and a.emb2img is None:
    p.error("--emb2img is required (or --dry-run)")
dev, t0 = a.device, time.time()
concepts = [int(c) for c in a.concepts.split(",")]
levels = [float(v) for v in a.levels.split(",")]
if levels[0] != 0:
    levels = [0.0] + levels
from_pairs = a.pairs is not None
# Generated images come from Emb2Img, trained on CCDI tiles here: private whatever the tile source
# (--dry-run generates nothing, so a dry run on a public slide is shareable). Test-pool tiles may be CCDI.
private = from_pairs or a.test_pool or not a.dry_run

# --- test-tile codes (the concept job's cache): fixed reference strengths and the --test-pool -------
cache = None
if a.codes_cache is not None:
    z = np.load(a.codes_cache)
    names = [str(n) for n in z["names"]]
    sae_name = a.sae.parent.name if a.sae.suffix == ".pt" else a.sae.name
    if sae_name not in names:
        sys.exit(f"{a.codes_cache} holds codes of {names}, not of this SAE ({sae_name})")
    j = names.index(sae_name)
    cache = {"rows": z["rows"], "idx": z[f"idx{j}"], "val": z[f"val{j}"].astype(np.float32), "name": sae_name}


def cache_ref(c: int) -> tuple[float, int]:
    """(99th percentile of concept c's activation where on, number of those tiles) on the cached test tiles."""
    v = cache["val"][cache["idx"] == c]
    return (float(np.percentile(v, 99)) if len(v) >= 20 else float(v.max()) if len(v) else 0.0), int(len(v))


# --- models ------------------------------------------------------------------------------
sae = load_sae(a.sae, dev).eval()
vit, mean, std, _ = build_model(VIRCHOW2, dev)
amp = dict(device_type="cuda", dtype=torch.float16) if dev.startswith("cuda") else dict(device_type="cpu", enabled=False)


@torch.inference_mode()
def embed(img01: torch.Tensor) -> torch.Tensor:
    """Virchow2 CLS of [b, 3, 256, 256] images in [0, 1], as picasso.emb2img.sample_eval.virchow_cls."""
    x = F.interpolate(img01, size=(224, 224), mode="bicubic", align_corners=False)
    with torch.autocast(**amp):
        return vit((x - mean) / std)[:, 0].float()


if a.dry_run:
    def generate_batch(cond, real01):   # stand-in for Emb2Img: the real tile, whatever the condition
        return real01.clone()
else:
    from diffusers import AutoencoderKL, PNDMScheduler
    from picasso.emb2img.model import Emb2Img
    from picasso.emb2img.sample_eval import SampleConfig, generate
    e2i = Emb2Img.load(a.emb2img, dev)
    vae = AutoencoderKL.from_pretrained(a.vae, torch_dtype=torch.float16).to(dev).eval()
    sched = PNDMScheduler.from_pretrained(a.sd_model, subfolder="scheduler")
    scfg = SampleConfig(checkpoint=a.emb2img, pairs_dir=pathlib.Path("."), output_dir=a.out,
                        num_steps=a.steps, guidance=a.guidance, device=dev)

    def generate_batch(cond, real01):
        # one generator per tile, seeded by the tile's row, so every condition of a tile starts
        # from the same noise (generate() draws all noise from one generator: call it per tile)
        outs = []
        for k in range(len(cond)):
            g = torch.Generator(device=dev).manual_seed(a.seed + k)
            outs.append(generate(e2i, vae, sched, cond[k:k + 1], scfg, g))
        return torch.cat(outs)

# --- tile pool: embeddings for choosing tiles, and a way to get pixels + exact CLS ------------
pool_emb = None                         # embeddings to encode (pairs, slide); the test pool has codes already
slide_of_row = None
if a.test_pool:
    import polars as pl
    from picasso.emb2img.pairs import TileItems
    ix = pl.read_parquet(a.data_root / "store" / a.store / f"cls_test.index.parquet")
    starts = ix["start"].to_numpy()
    pos = np.searchsorted(starts, cache["rows"], side="right") - 1
    slide_of_row = ix["slide_id"].to_numpy()[pos]
    local_of_row = cache["rows"] - starts[pos]
    summ = pl.read_parquet(a.data_root / "tiles" / "slides_summary.parquet")
    path_of = {sid: pth for sid, pth in zip(summ["slide_id"], summ["path"]) if pth}
    has_file = np.array([sid in path_of for sid in slide_of_row])
    pool_name = f"held-out test tiles of {a.codes_cache.name} ({len(cache['rows']):,} tiles, {has_file.sum():,} with a slide file)"
    _tiles_tbl = {}

    def tiles_u8(rows):
        keys = []
        for r in rows:
            sid = slide_of_row[r]
            if sid not in _tiles_tbl:
                _tiles_tbl[sid] = pl.read_parquet(a.data_root / "tiles" / sid / "tiles.parquet").select("x", "y", "tile_l0")
            x, y, t = _tiles_tbl[sid].row(int(local_of_row[r]))
            keys.append((path_of[sid], int(x), int(y), int(t)))
        items = TileItems(keys, 256, 256)
        return np.stack([items[k][0].numpy() for k in range(len(keys))])
elif from_pairs:
    pool_emb = torch.from_numpy(np.load(a.pairs / "test_emb.npy")).float()
    pool_tiles = np.load(a.pairs / "test_tiles.npy", mmap_mode="r")
    pool_name = f"Emb2Img test pairs ({len(pool_emb):,} tiles)"

    def tiles_u8(rows):
        return np.asarray(pool_tiles[np.sort(rows)])[np.argsort(np.argsort(rows))]
else:
    import h5py, openslide
    with h5py.File(a.features, "r") as f:
        coords = f["coords"][:].astype(np.int64)
        feats = f["features"][:]
    pool_emb = torch.from_numpy(feats[:, :sae.cfg.d_model]).float()
    tile_l0 = a.tile_l0
    if tile_l0 is None:
        ph5 = a.features.parents[1] / "patches" / f"{a.features.stem}_patches.h5"
        tile_l0 = 512
        if ph5.exists():
            with h5py.File(ph5, "r") as f:
                tile_l0 = int(f["coords"].attrs["patch_size_level0"])
    slide = openslide.OpenSlide(str(a.slide))
    pool_name = f"{a.slide.name} ({len(coords):,} tiles, {tile_l0} px at level 0)"

    def tiles_u8(rows):
        out = []
        for r in rows:
            x, y = (int(v) for v in coords[r])
            im = slide.read_region((x, y), 0, (tile_l0, tile_l0)).convert("RGB").resize((256, 256), Image.LANCZOS)
            out.append(np.asarray(im))
        return np.stack(out)

# Sparse top-k codes of the pool (as TopKSAE.encode: the k highest pre-activations, no clamping).
if a.test_pool:
    pool_idx, pool_val = cache["idx"], cache["val"]
    usable = has_file
else:
    with torch.inference_mode():
        parts = [sae.pre_activation(pool_emb[s:s + 8192].to(dev)).topk(sae.cfg.top_k, dim=-1) for s in range(0, len(pool_emb), 8192)]
    pool_idx = torch.cat([q.indices.cpu() for q in parts]).numpy()
    pool_val = torch.cat([q.values.cpu() for q in parts]).float().numpy()
    usable = np.ones(len(pool_idx), bool)


def pool_act(c: int) -> np.ndarray:
    return np.where(pool_idx == c, pool_val, 0).sum(1)


def to01(u8):
    return torch.from_numpy(np.ascontiguousarray(u8)).to(dev).permute(0, 3, 1, 2).float() / 255


def to_u8(img01):
    return (img01.permute(0, 2, 3, 1).cpu().numpy() * 255).round().astype(np.uint8)


def pixel_measures(u8):
    x = u8.astype(np.float32)
    gray = x.mean(-1)
    return {"nuclei_share": ((gray < 110) & (x[..., 2] > x[..., 0])).mean(axis=(1, 2)),   # dark and blue
            "red_share": (((x[..., 0] - x[..., 2]) >= 40) & (gray < 220)).mean(axis=(1, 2)),
            "glass_share": (gray >= 220).mean(axis=(1, 2))}


@torch.inference_mode()
def score(gen01, c, cls_orig, cond):
    e = embed(gen01)
    pre = sae.pre_activation(e)[:, c]
    on = sae.encode(e)[:, c] > 0
    m = {"cond_concept_pre": sae.pre_activation(cond)[:, c].cpu().numpy(),   # what was asked for
         "concept_pre": pre.cpu().numpy(), "concept_on": on.cpu().numpy().astype(float),   # what came out
         "cos_to_tile_cls": F.cosine_similarity(e, cls_orig).cpu().numpy()}
    m.update(pixel_measures(to_u8(gen01)))
    return m


def mean_of(m):
    return {k: round(float(np.mean(v)), 4) for k, v in m.items()}


def label(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 7 * len(text) + 6, 14), fill=(0, 0, 0))
    d.text((3, 1), text, fill=(255, 255, 0))
    return im


def save_grid(path, real_u8, cols, names):
    """Rows = tiles; first column the real tile, then one column per condition (labelled on row 1)."""
    W, rows = 256, []
    for k in range(len(real_u8)):
        ims = [Image.fromarray(real_u8[k])] + [Image.fromarray(col[k]) for col in cols]
        if k == 0:
            ims = [label(im.copy(), n) for im, n in zip(ims, ["real tile"] + names)]
        rows.append(np.concatenate([np.asarray(im) for im in ims], 1))
    Image.fromarray(np.concatenate(rows, 0)).save(path, quality=88)


a.out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(a.seed)
summary = {"pool": pool_name, "private": private, "levels_x_ref": levels, "concepts": {}}
for c in concepts:
    act = pool_act(c)
    on = act > 0
    if cache is not None:
        ref, n_ref = cache_ref(c)
        ref_source = f"99th percentile where on, {n_ref:,} of {len(cache['rows']):,} held-out test tiles"
    else:
        ref = float(np.percentile(act[on], 99)) if on.sum() >= 20 else float(act.max())
        ref_source = f"99th percentile where on, {int(on.sum()):,} tiles of the pool" if on.sum() >= 20 else "pool maximum (fewer than 20 tiles on)"
    res = {"freq_in_pool": float(on.mean()), "n_on": int(on.sum()), "ref_activation": ref, "ref_source": ref_source}
    print(f"#{c}: on {100 * on.mean():.2f}% of {pool_name}, ref activation {ref:.2f} ({ref_source})", flush=True)
    if a.mode in ("raise", "both") and ref > 0:
        off = np.flatnonzero(~on & usable)
        rows = np.sort(rng.choice(off, min(a.n_tiles, len(off)), replace=False))
        real = tiles_u8(rows)
        real01 = to01(real)
        cls = embed(real01)                          # exact CLS of the tiles as read here
        cols, per = [], {}
        for s in levels:
            cond = cls + s * ref * sae.W_dec.data[c]
            g = generate_batch(cond, real01)
            cols.append(to_u8(g))
            per[f"{s:g}x"] = score(g, c, cls, cond)
        save_grid(a.out / f"raise_{c}.jpg", real, cols, [f"+{s:g} x ref" for s in levels])
        res["raise"] = {"tiles": rows.tolist(), "strength_abs": [round(s * ref, 3) for s in levels],
                        "mean": {k: mean_of(v) for k, v in per.items()},
                        "per_tile": {k: {kk: np.round(vv, 4).tolist() for kk, vv in v.items()} for k, v in per.items()}}
        print("  raise (asked -> generated pre-activation, share on):",
              {k: (v["cond_concept_pre"], v["concept_pre"], v["concept_on"]) for k, v in res["raise"]["mean"].items()}, flush=True)
    if a.mode in ("remove", "both") and (on & usable).sum() > 0:
        rows = []
        per_slide = {}
        for r in np.argsort(-act, kind="stable"):
            if act[r] <= 0 or len(rows) == a.n_tiles:
                break
            if not usable[r]:
                continue
            if slide_of_row is not None:                 # test pool: spread the tiles over slides
                sid = slide_of_row[r]
                if per_slide.get(sid, 0) >= a.per_slide:
                    continue
                per_slide[sid] = per_slide.get(sid, 0) + 1
            rows.append(int(r))
        rows = np.array(rows, dtype=np.int64)
        real = tiles_u8(rows)
        real01 = to01(real)
        cls = embed(real01)
        with torch.inference_mode():
            f = sae.encode(cls)
            rec = sae.decode(f)[:, -1]
            f0 = f.clone(); f0[:, c] = 0
            rec0 = sae.decode(f0)[:, -1]
            minus = cls - f[:, c:c + 1] * sae.W_dec.data[c]
        conds = {"cls": cls, "sae_recon": rec, "recon_without": rec0, "cls_minus": minus}
        cols, per = [], {}
        for k, cond in conds.items():
            g = generate_batch(cond, real01)
            cols.append(to_u8(g))
            per[k] = score(g, c, cls, cond)
        save_grid(a.out / f"remove_{c}.jpg", real, cols, ["from CLS", "SAE recon", "recon, concept=0", "CLS - concept"])
        res["remove"] = {"tiles": rows.tolist(), "activation_on_tiles": np.round(act[rows], 3).tolist(),
                         "mean": {k: mean_of(v) for k, v in per.items()},
                         "per_tile": {k: {kk: np.round(vv, 4).tolist() for kk, vv in v.items()} for k, v in per.items()}}
        print("  remove (asked -> generated pre-activation, share on):",
              {k: (v["cond_concept_pre"], v["concept_pre"], v["concept_on"]) for k, v in res["remove"]["mean"].items()}, flush=True)
    summary["concepts"][str(c)] = res
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")

try:
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True, cwd=ROOT).stdout.strip())
except OSError:
    commit, dirty = "", None
(a.out / "run_info.json").write_text(json.dumps(
    {"git_commit": commit, "git_uncommitted_changes": dirty, "argv": sys.argv, "private_outputs": private,
     "dry_run": a.dry_run, "seconds": round(time.time() - t0, 1)}, indent=1) + "\n")
print(f"wrote {a.out} ({time.time() - t0:.0f} s){'  PRIVATE: CCDI tiles / CCDI-trained Emb2Img' if private else ''}")
