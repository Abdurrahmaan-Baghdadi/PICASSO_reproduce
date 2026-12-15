"""Stage 2 (docs/brats_path_plan.md): embed BraTS-Path patches the way our slide tiles were embedded.

Our tiles are 256 px at 0.5 um/px (128 um wide), resized to 224 for the encoder. Each patch is
centre-cropped to the same physical field (--field-um / --um-per-px pixels; the 2024 paper says
the label refers to the patch centre), resized to 256 (Lanczos, as picasso.embed reads slides) and then
to 224 (bicubic). The patch magnification is not documented: run a --sample pilot at --um-per-px 0.5
and 0.25 and keep the one that stage 3 (provenance) matches better.

Encoders (fields written):
  virchow2  cls [1280] (the SAE input) and meanpatch [1280]; same model code as picasso.embed
  uni2      cls [1536] (MahmoodLab/UNI2-h, timm, as on its model card)
  conch     cls [512] image embedding before the contrastive projection, proj [512] projected and
            normalised (for zero-shot text scores, stage 7); needs the `conch` package and access
Patches are read as files or, for the 2026 tar shards, by byte offset inside the shard (stage 1
records tar_offset / tar_size), so nothing is unpacked.
Shards: one process per GPU / array task (--shard, --num-shards; default from SLURM_ARRAY_*).
Each writes <field>_shard<i>of<n>.npy (fp16) and rows_shard<i>of<n>.npy (row numbers of
patches.parquet) and done_shard<i>of<n>; brats_common.load_embeddings stitches them.

Parity (gate E1): --parity reads --parity-n tiles of slides under --data-root (tiles/, slides_summary
with paths, embeddings/<encoder>/), embeds them through this script's preprocessing and compares with
the stored TRIDENT features: cosine must be >= 0.99. Run it before the full job.

    python scripts/brats_embed.py --patches $OUT/patches.parquet --raw $RAW --encoder virchow2 \\
        --out $OUT/embeddings/virchow2_um0.50 [--sample 2000] [--um-per-px 0.25]
    python scripts/brats_embed.py --encoder uni2 --parity --data-root $DATA_ROOT --out $OUT/parity_uni2
--dry-run replaces the encoder by brats_common.fake_embed (no GPU, no weights) for pipeline tests.
"""
import argparse, json, os, pathlib, sys, time

import numpy as np
import polars as pl
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from brats_common import ENCODER_DIM, fake_embed, open_patch, shard_tag

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--encoder", required=True, choices=sorted(ENCODER_DIM))
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--patches", type=pathlib.Path)
p.add_argument("--raw", type=pathlib.Path)
p.add_argument("--um-per-px", type=float, default=0.5, help="assumed patch resolution")
p.add_argument("--field-um", type=float, default=128.0, help="physical width of one of our tiles (256 px x 0.5)")
p.add_argument("--tile-px", type=int, default=256)
p.add_argument("--input-px", type=int, default=224)
p.add_argument("--only", default="all", choices=["all", "labelled"])
p.add_argument("--sample", type=int, default=0, help="embed only this many random patches (pilot)")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--shard", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", 0)))
p.add_argument("--num-shards", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1)))
p.add_argument("--batch", type=int, default=128)
p.add_argument("--workers", type=int, default=16)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--dry-run", action="store_true")
p.add_argument("--parity", action="store_true")
p.add_argument("--data-root", type=pathlib.Path, help="--parity: DATA_ROOT with tiles/ and embeddings/")
p.add_argument("--parity-n", type=int, default=2000)
p.add_argument("--parity-slides", type=int, default=20)
a = p.parse_args()


# --- encoders ----------------------------------------------------------------------------------
class Encoder:
    """to_input(PIL 256 px tile) -> tensor, and __call__(batch) -> {field: float32 array}."""

    def __init__(self, name: str, device: str, dry: bool):
        self.name, self.device, self.dry = name, device, dry
        self.preprocess = None
        if dry:
            return
        if name == "virchow2":
            from picasso.embed import VIRCHOW2, build_model
            self.model, self.mean, self.std, self.n_reg = build_model(VIRCHOW2, device)
        elif name == "uni2":
            import timm
            kw = dict(img_size=224, patch_size=14, depth=24, num_heads=24, init_values=1e-5, embed_dim=1536,
                      mlp_ratio=2.66667 * 2, num_classes=0, no_embed_class=True, mlp_layer=timm.layers.SwiGLUPacked,
                      act_layer=torch.nn.SiLU, reg_tokens=8, dynamic_img_size=True)
            self.model = timm.create_model("hf-hub:MahmoodLab/UNI2-h", pretrained=True, **kw).eval().requires_grad_(False).to(device)
            self.mean = torch.tensor((0.485, 0.456, 0.406), device=device).view(1, 3, 1, 1)
            self.std = torch.tensor((0.229, 0.224, 0.225), device=device).view(1, 3, 1, 1)
        elif name == "conch":
            from conch.open_clip_custom import create_model_from_pretrained
            self.model, self.preprocess = create_model_from_pretrained("conch_ViT-B-16", "hf_hub:MahmoodLab/conch")
            self.model = self.model.eval().requires_grad_(False).to(device)

    def to_input(self, tile: Image.Image) -> torch.Tensor:
        if self.preprocess is not None:                # CONCH: its own resize / crop / normalisation
            return self.preprocess(tile)
        inp = tile if tile.width == a.input_px else tile.resize((a.input_px, a.input_px), Image.BICUBIC)
        return torch.from_numpy(np.asarray(inp, dtype=np.uint8).copy()).permute(2, 0, 1)

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor) -> dict[str, np.ndarray]:
        if self.dry:
            return {"cls": fake_embed(x.permute(0, 2, 3, 1).numpy(), ENCODER_DIM[self.name])}
        x = x.to(self.device, non_blocking=True)
        cuda = self.device.startswith("cuda")
        if self.name == "conch":
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                feat = self.model.encode_image(x, proj_contrast=False, normalize=False)
                proj = self.model.encode_image(x, proj_contrast=True, normalize=True)
            return {"cls": feat.float().cpu().numpy(), "proj": proj.float().cpu().numpy()}
        dt = torch.float16 if cuda else torch.float32
        x = x.to(dt).div_(255).sub_(self.mean.to(dt)).div_(self.std.to(dt))
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            out = self.model(x)
        if self.name == "virchow2":                    # [b, 1 + registers + 256, 1280]
            return {"cls": out[:, 0].float().cpu().numpy(),
                    "meanpatch": out[:, 1 + self.n_reg:].float().mean(1).cpu().numpy()}
        return {"cls": out.float().cpu().numpy()}       # UNI2-h with num_classes=0: the class token


def to_tile(img: Image.Image, crop_px: int) -> Image.Image | None:
    """Centre crop of crop_px, resized to tile_px as picasso.embed resizes slide regions; None if too small."""
    img = img.convert("RGB")
    if img.width < crop_px or img.height < crop_px:
        return None
    l, t = (img.width - crop_px) // 2, (img.height - crop_px) // 2
    tile = img.crop((l, t, l + crop_px, t + crop_px))
    return tile if crop_px == a.tile_px else tile.resize((a.tile_px, a.tile_px), Image.LANCZOS)


class Patches(Dataset):
    """Patches as files under --raw or as (offset, size) byte ranges inside uncompressed tar shards."""

    def __init__(self, paths, offsets, sizes, enc: Encoder, crop_px: int):
        self.paths, self.offsets, self.sizes, self.enc, self.crop_px = paths, offsets, sizes, enc, crop_px

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with open_patch(a.raw, self.paths[i], self.offsets[i], self.sizes[i]) as im:
            tile = to_tile(im, self.crop_px)
        ok = tile is not None
        if not ok:
            tile = Image.new("RGB", (a.tile_px, a.tile_px))
        return self.enc.to_input(tile), ok, i


def write(fields: dict[str, np.ndarray], rows: np.ndarray, info: dict):
    tag = shard_tag(a.shard, a.num_shards)
    for f, x in fields.items():
        np.save(a.out / f"{f}_{tag}.npy", x.astype(np.float16))
    np.save(a.out / f"rows_{tag}.npy", rows.astype(np.int64))
    (a.out / f"run_info_{tag}.json").write_text(json.dumps(info, indent=2) + "\n")
    (a.out / f"done_{tag}").write_text("ok\n")


def run_parity(enc: Encoder):
    from picasso.embed import SlideTiles
    root = a.data_root
    summ = pl.read_parquet(root / "tiles" / "slides_summary.parquet")
    if "path" not in summ.columns:
        sys.exit("slides_summary.parquet has no path column: run scripts/add_slide_paths.py")
    summ = summ.filter(pl.col("path").map_elements(lambda s: bool(s) and os.path.exists(s), return_dtype=pl.Boolean))
    emb_dir = root / "embeddings" / a.encoder
    summ = summ.filter(pl.col("slide_id").map_elements(lambda s: (emb_dir / f"{s}.cls.npy").exists(), return_dtype=pl.Boolean))
    if summ.height == 0:
        sys.exit(f"no slide under {root} has both an existing slide file and {emb_dir}/<slide>.cls.npy")
    rng = np.random.default_rng(a.seed)
    pick = rng.choice(summ.height, min(a.parity_slides, summ.height), replace=False)
    per = max(1, a.parity_n // len(pick))
    cos_all, rows = [], []
    for j in pick:
        sid, path = summ["slide_id"][int(j)], summ["path"][int(j)]
        tiles = pl.read_parquet(root / "tiles" / sid / "tiles.parquet")
        ref = np.load(emb_dir / f"{sid}.cls.npy", mmap_mode="r")
        idx = np.sort(rng.choice(tiles.height, min(per, tiles.height), replace=False))
        ds = SlideTiles(path, tiles[idx.tolist()], a.tile_px, a.input_px)
        xs = []
        for k in range(len(ds)):
            _, raw, _ = ds[k]
            raw = raw.numpy() if raw.ndim == 3 and raw.shape[-1] == 3 else raw.permute(1, 2, 0).numpy()
            xs.append(enc.to_input(Image.fromarray(raw)))
        got = np.concatenate([enc(torch.stack(xs[b:b + a.batch]))["cls"] for b in range(0, len(xs), a.batch)])
        want = np.asarray(ref[idx], np.float32)
        c = (got * want).sum(1) / (np.linalg.norm(got, axis=1) * np.linalg.norm(want, axis=1))
        cos_all.append(c)
        rows.append({"slide_id": sid, "n": len(idx), "cos_mean": float(c.mean()), "cos_min": float(c.min())})
        print(f"{sid}: {len(idx)} tiles, cosine mean {c.mean():.4f} min {c.min():.4f}", flush=True)
    c = np.concatenate(cos_all)
    res = {"encoder": a.encoder, "tiles": int(len(c)), "cos_mean": float(c.mean()), "cos_p01": float(np.percentile(c, 1)),
           "cos_min": float(c.min()), "gate_E1_pass": bool(c.mean() >= 0.99), "slides": rows, "dry_run": a.dry_run}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "parity.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"parity {a.encoder}: {len(c)} tiles, mean cosine {c.mean():.4f} (1st pct {res['cos_p01']:.4f}) "
          f"-> gate E1 {'PASS' if res['gate_E1_pass'] else 'FAIL'}")


enc = Encoder(a.encoder, a.device, a.dry_run)
if a.parity:
    if not a.data_root:
        sys.exit("--parity needs --data-root")
    run_parity(enc)
    sys.exit(0)

if not (a.patches and a.raw):
    sys.exit("give --patches and --raw")
df = pl.read_parquet(a.patches).with_row_index("row")
if a.only == "labelled":
    df = df.filter(pl.col("labelled"))
if a.sample:
    df = df.sample(n=min(a.sample, df.height), seed=a.seed).sort("row")
df = df[a.shard::a.num_shards]
a.out.mkdir(parents=True, exist_ok=True)
tag = shard_tag(a.shard, a.num_shards)
if (a.out / f"done_{tag}").exists():
    sys.exit(f"{a.out}/done_{tag} exists: shard already done")
for old in a.out.glob("done_shard*"):
    if not old.name.endswith(f"of{a.num_shards}"):
        sys.exit(f"{old} is from a run with another shard count: use a new --out")

crop_px = int(round(a.field_um / a.um_per_px))
tar_cols = "tar_offset" in df.columns
ds = Patches(df["path"].to_list(), df["tar_offset"].to_list() if tar_cols else [-1] * df.height,
             df["tar_size"].to_list() if tar_cols else [-1] * df.height, enc, crop_px)
dl = DataLoader(ds, batch_size=a.batch, num_workers=a.workers, pin_memory=a.device.startswith("cuda"))
out: dict[str, np.ndarray] = {}
ok_all = np.zeros(len(ds), bool)
t0 = time.time()
for x, ok, idx in dl:
    res = enc(x)
    for f, v in res.items():
        if f not in out:
            out[f] = np.zeros((len(ds), v.shape[1]), np.float16)
        out[f][idx.numpy()] = v.astype(np.float16)
    ok_all[idx.numpy()] = ok.numpy()
    done = int(idx.max()) + 1
    if done % (a.batch * 50) < a.batch:
        print(f"{done:,}/{len(ds):,} patches, {done / (time.time() - t0):.0f}/s", flush=True)
rows = df["row"].to_numpy()
if not ok_all.all():
    print(f"{(~ok_all).sum():,} patches smaller than the {crop_px} px crop: dropped", file=sys.stderr)
out = {f: v[ok_all] for f, v in out.items()}
dt = time.time() - t0
write(out, rows[ok_all], {"encoder": a.encoder, "um_per_px": a.um_per_px, "crop_px": crop_px, "field_um": a.field_um,
                          "n": int(ok_all.sum()), "dropped_small": int((~ok_all).sum()), "seconds": dt,
                          "per_s": len(ds) / max(dt, 1e-9), "sample": a.sample, "only": a.only, "dry_run": a.dry_run})
print(f"{a.encoder} shard {a.shard}/{a.num_shards}: {ok_all.sum():,} patches in {dt:.0f} s -> {a.out}")
