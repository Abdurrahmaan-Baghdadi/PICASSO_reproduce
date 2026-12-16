"""Package trained SAEs for sharing inside the lab (UT Box), never for GitHub.

The SAEs were trained partly on CCDI-MCI (controlled access), so their weights are DUA material: share
them only with lab members covered by the CCDI data use agreement, on UT-approved storage.

For each run it writes <out>/<run>/:
  sae.safetensors   W_enc [d_model, d_sae], b_enc [d_sae], W_dec [d_sae, d_model], b_dec [d_model] (float32,
                    or float16 with --fp16)
  config.json       d_model, d_sae, top_k, aux_k, aux_alpha (enough for picasso.model.load), plus encoder,
                    field, normalize_input and the training settings (no file paths)
  input_norm.npz    mean and std of the training store, only for runs with normalize_input
  eval.json         the run's test-set evaluation (explained variance, dead concepts, baselines), no paths
  log.jsonl         training log
and at the top: README.md (what the files are, how to load them with or without this repository, the
data note), MANIFEST.tsv (one row per run with its main numbers) and SHA256SUMS.

    python scripts/export_saes.py --runs main --out $WORK/picasso_saes_$(date +%F)
    python scripts/export_saes.py --runs all --out ...            # every run of ablations/sae_brain.tsv
    python scripts/export_saes.py --runs virchow2_cls_x32_k30_seed42,uni2_cls_x32_k30_seed42 --out ...
"""
import argparse, csv, datetime, hashlib, json, os, pathlib, shutil, sys

import numpy as np
import torch

from picasso.model import load

ROOT = pathlib.Path(__file__).resolve().parents[1]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--runs", default="main", help="main (x32 k30, seeds 42-44, both encoders) | all | comma list")
p.add_argument("--table", type=pathlib.Path, default=ROOT / "ablations" / "sae_brain.tsv")
p.add_argument("--sae-root", type=pathlib.Path, help="default $OUTPUT_ROOT/sae")
p.add_argument("--data-root", type=pathlib.Path, help="default $DATA_ROOT (store mean/std for normalize_input runs)")
p.add_argument("--out", required=True, type=pathlib.Path)
p.add_argument("--fp16", action="store_true", help="store weights as float16 (half the size)")
a = p.parse_args()

sae_root = a.sae_root or pathlib.Path(os.environ.get("OUTPUT_ROOT", "")) / "sae"
data_root = a.data_root or pathlib.Path(os.environ.get("DATA_ROOT", ""))
with open(a.table) as f:
    table = {r["run_name"]: r for r in csv.DictReader(f, delimiter="\t")}
if a.runs == "all":
    runs = list(table)
elif a.runs == "main":
    runs = [r for r, row in table.items() if "main" in row.get("groups", "").split(",")]
else:
    runs = [r.strip() for r in a.runs.split(",") if r.strip()]
missing = [r for r in runs if not (sae_root / r / "sae.pt").exists()]
if missing:
    sys.exit(f"no sae.pt under {sae_root} for: {', '.join(missing)}")
if a.out.exists() and any(a.out.iterdir()):
    sys.exit(f"{a.out} is not empty: use a new folder")
a.out.mkdir(parents=True, exist_ok=True)
DROP = ("store_dir", "output_dir", "checkpoint", "device", "data_root", "output_root")


def clean(d):
    """Copy of a settings / results dict without file paths."""
    if isinstance(d, dict):
        return {k: clean(v) for k, v in d.items() if k not in DROP and not (isinstance(v, str) and v.startswith("/"))}
    return d


def sha(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


from safetensors.torch import save_file

rows, sums = [], []
for run in runs:
    src = sae_root / run
    with open(src / "sae.pt", "rb") as fd:
        header = json.loads(fd.readline())
    sae = load(src / "sae.pt", "cpu")
    info = table.get(run, {})
    train_cfg = json.loads((src / "config.json").read_text()) if (src / "config.json").exists() else {}
    field = header.get("field") or train_cfg.get("field", "cls")
    norm = bool(header.get("normalize_input") or train_cfg.get("normalize_input"))
    encoder = info.get("encoder") or run.split("_")[0]
    dst = a.out / run
    dst.mkdir()
    dtype = torch.float16 if a.fp16 else torch.float32
    save_file({k: v.detach().to(dtype).contiguous() for k, v in sae.state_dict().items()}, str(dst / "sae.safetensors"))
    cfg = {"d_model": sae.cfg.d_model, "d_sae": sae.cfg.d_sae, "top_k": sae.cfg.top_k, "aux_k": sae.cfg.aux_k,
           "aux_alpha": sae.cfg.aux_alpha, "run_name": run, "encoder": encoder, "field": field,
           "normalize_input": norm, "matryoshka_prefixes": train_cfg.get("n_prefixes", 1),
           "dtype": "float16" if a.fp16 else "float32", "training": clean(train_cfg)}
    (dst / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if norm:
        from picasso.loader import EmbeddingStore
        store = EmbeddingStore(data_root / "store" / info.get("store", encoder), field, "train")
        np.savez(dst / "input_norm.npz", mean=store.mean.cpu().numpy().astype(np.float32),
                 std=store.std.cpu().numpy().astype(np.float32))
    ev = {}
    if (src / "eval" / "summary.json").exists():
        ev = clean(json.loads((src / "eval" / "summary.json").read_text()))
        (dst / "eval.json").write_text(json.dumps(ev, indent=2) + "\n")
    if (src / "log.jsonl").exists():
        shutil.copy2(src / "log.jsonl", dst / "log.jsonl")
    for f in sorted(dst.iterdir()):
        sums.append(f"{sha(f)}  {run}/{f.name}")
    rows.append({"run": run, "encoder": encoder, "field": field, "d_model": sae.cfg.d_model, "d_sae": sae.cfg.d_sae,
                 "top_k": sae.cfg.top_k, "normalize_input": norm, "seed": info.get("seed", ""),
                 "explained_variance_test": ev.get("explained_variance", ""), "dead_concepts": ev.get("n_dead", ""),
                 "size_mb": round((dst / "sae.safetensors").stat().st_size / 2**20)})
    print(f"{run}: d_model {sae.cfg.d_model}, d_sae {sae.cfg.d_sae}, EV {ev.get('explained_variance', '?')}", flush=True)
    del sae

with open(a.out / "MANIFEST.tsv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
    w.writeheader()
    w.writerows(rows)
(a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n")

readme = f"""# PICASSO-style sparse autoencoders on brain-tumour tile embeddings

Exported {datetime.date.today().isoformat()}: {len(rows)} SAEs (see `MANIFEST.tsv`).

> **Lab only.** These SAEs were trained on tile embeddings of TCGA-GBM, TCGA-LGG and CCDI-MCI slides.
> CCDI-MCI is controlled access, so the weights fall under our CCDI data use agreement: keep them with
> lab members covered by it, on UT-approved storage (e.g. UT Box). Do not post them publicly, put them
> on GitHub or personal cloud storage, or upload them to cloud AI tools.

## What the models take as input

| Encoder | Input | d_model |
|---|---|---|
| `virchow2_cls_*` | Virchow2 (paige-ai/Virchow2) class token | 1280 |
| `virchow2_meanpatch_*` | Virchow2 mean of the patch tokens | 1280 |
| `uni2_cls_*` | UNI2-h (MahmoodLab/UNI2-h) class token | 1536 |

Embeddings were computed with TRIDENT on 256 px tiles at 20x (about 0.5 um/px), resized to 224 px.
Inputs from a different tiling or magnification will shift the concepts.

## Files per model

- `sae.safetensors`: `W_enc` [d_model, d_sae], `b_enc` [d_sae], `W_dec` [d_sae, d_model] (unit-norm rows),
  `b_dec` [d_model].
- `config.json`: sizes, `top_k`, encoder, field, `normalize_input`, training settings.
- `input_norm.npz`: only if `normalize_input` is true; z-score inputs with its `mean` and `std` first.
- `eval.json`: test-set numbers (explained variance, dead concepts, PCA and k-means baselines).
- `log.jsonl`: training log.
Check downloads with `shasum -a 256 -c SHA256SUMS`.

## How to use a model

Encoding is TopK: keep the `top_k` largest pre-activations of each tile (negative ones set to 0).

```python
import json, numpy as np
from safetensors.numpy import load_file

run = "virchow2_cls_x32_k30_seed42"
w = load_file(f"{{run}}/sae.safetensors")
cfg = json.load(open(f"{{run}}/config.json"))
x = ...                                   # [n, d_model] embeddings, float32
if cfg["normalize_input"]:
    s = np.load(f"{{run}}/input_norm.npz"); x = (x - s["mean"]) / s["std"]
pre = (x - w["b_dec"]) @ w["W_enc"] + w["b_enc"]          # [n, d_sae]
k = cfg["top_k"]
idx = np.argpartition(-pre, k - 1, axis=1)[:, :k]          # active concept ids per tile
val = np.maximum(np.take_along_axis(pre, idx, 1), 0)       # their activations
recon = np.einsum("nk,nkd->nd", val, w["W_dec"][idx]) + w["b_dec"]
```

With the project code (`pip install -e .` in the repository): `from picasso.model import load;
sae = load("{rows[0]['run']}")` (a folder with `sae.safetensors` and `config.json`); then
`codes, recon = sae(torch.from_numpy(x))` (apply `input_norm.npz` first if there is one).

Concept ids are only comparable within one model. Seeds 42, 43 and 44 of the same setting learn
different ids for similar concepts; the comparison report matches them.
"""
(a.out / "README.md").write_text(readme)
total = sum(f.stat().st_size for f in a.out.rglob("*") if f.is_file())
print(f"{len(rows)} SAEs, {total / 2**30:.1f} GiB -> {a.out}")
