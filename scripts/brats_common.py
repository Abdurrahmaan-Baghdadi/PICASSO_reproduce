"""Shared helpers for the BraTS-Path stages (docs/brats_path_plan.md). Imported by scripts/brats_*.py."""
from __future__ import annotations

import hashlib
import io
import os
import pathlib
import re

import numpy as np
import polars as pl

# The nine BraTS-Path classes (Bakas et al., arXiv 2405.10871; BraTS-Lighthouse 2025 task 10)
CLASSES = ("CT", "PN", "MP", "NC", "IC", "WM", "LI", "DM", "PL")
CLASS_NAMES = {
    "CT": "cellular tumour", "PN": "pseudopalisading necrosis", "MP": "microvascular proliferation",
    "NC": "geographic necrosis", "IC": "infiltration into the cortex", "WM": "penetration into white matter",
    "LI": "leptomeningeal infiltration", "DM": "dense macrophages", "PL": "presence of lymphocytes",
}
BACKGROUND = "BG"
_ALIASES = {
    "ct": "CT", "cellulartumor": "CT", "cellulartumour": "CT",
    "pn": "PN", "pseudopalisadingnecrosis": "PN", "pseudopalisading": "PN",
    "mp": "MP", "microvascularproliferation": "MP",
    "nc": "NC", "necrosis": "NC", "geographicnecrosis": "NC",
    "ic": "IC", "infiltrationintothecortex": "IC", "cortexinfiltration": "IC", "corticalinfiltration": "IC",
    "wm": "WM", "whitematter": "WM", "penetrationintowhitematter": "WM",
    "li": "LI", "leptomeningealinfiltration": "LI", "leptomeningialinfiltration": "LI",
    "dm": "DM", "densemacrophages": "DM", "macrophages": "DM", "regionswithdensemacrophages": "DM",
    "pl": "PL", "lymphocytes": "PL", "presenceoflymphocytes": "PL",
    "bg": BACKGROUND, "background": BACKGROUND, "none": BACKGROUND,
}
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
TCGA_SLIDE = re.compile(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(?:-[0-9]{2}[A-Z]-[0-9]{2}-[A-Z]{2}[0-9])?", re.I)
ENCODER_DIM = {"virchow2": 1280, "uni2": 1536, "conch": 512}
TCGA_PATIENT = re.compile(r"^TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", re.I)


def patient_of(slide):
    """The TCGA patient barcode (first 12 characters, e.g. TCGA-06-0125) of a slide id; other ids are returned
    unchanged, so a slide without a barcode is its own patient."""
    if slide is None:
        return None
    m = TCGA_PATIENT.match(str(slide))
    return m.group(0).upper() if m else str(slide)


# BraTS 2026 (Task 5) codes labels as 0-9 in .cls files. The order below is ASSUMED (the paper's class
# order, then background) until the release notes confirm it; brats_inventory.py --class-order overrides it.
DEFAULT_CODE_ORDER = (*CLASSES, "BG")


def stem_of(name: str) -> str:
    """File or WebDataset key name without folders and image/label extensions ('a/b/x.jpg' -> 'x')."""
    base = os.path.basename(str(name).strip())
    while True:
        root, ext = os.path.splitext(base)
        if ext.lower() in (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".cls", ".txt", ".json") and root:
            base = root
        else:
            return base


def open_patch(raw, path: str, offset=None, size=None):
    """PIL image of one patch: a file under raw, or (offset, size) bytes inside an uncompressed tar shard."""
    from PIL import Image
    full = os.path.join(str(raw), path)
    if offset is None or offset < 0:
        return Image.open(full)
    with open(full, "rb") as f:
        f.seek(int(offset))
        data = f.read(int(size))
    return Image.open(io.BytesIO(data))


def norm_label(s) -> str | None:
    """A class code (CT ... PL or BG) for a label string such as 'CT', 'cellular_tumor', 'Necrosis'; else None."""
    if s is None:
        return None
    key = re.sub(r"[^a-z]", "", str(s).lower())
    return _ALIASES.get(key)


def label_matrix(df: pl.DataFrame) -> np.ndarray:
    """Boolean [n, 9] class matrix from the lab_<C> columns of patches.parquet."""
    return np.stack([df[f"lab_{c}"].to_numpy() for c in CLASSES], 1).astype(bool)


def shard_tag(shard: int, num_shards: int) -> str:
    return f"shard{shard}of{num_shards}"


def load_embeddings(d: pathlib.Path, field: str = "cls") -> tuple[np.ndarray, np.ndarray]:
    """(rows, X) from scripts/brats_embed.py shards in ``d``: rows index patches.parquet, sorted."""
    d = pathlib.Path(d)
    parts = sorted(d.glob(f"{field}_shard*.npy"))
    if not parts:
        raise FileNotFoundError(f"no {field}_shard*.npy in {d}")
    rows, xs = [], []
    for p in parts:
        tag = p.name[len(field) + 1:-4]
        if not (d / f"done_{tag}").exists():
            raise RuntimeError(f"{p} has no done_{tag}: that shard did not finish")
        rows.append(np.load(d / f"rows_{tag}.npy"))
        xs.append(np.load(p))
    rows = np.concatenate(rows)
    X = np.concatenate(xs)
    order = np.argsort(rows, kind="stable")
    if len(np.unique(rows)) != len(rows):
        raise RuntimeError(f"{d}: shards overlap (same patch embedded twice); were shard counts mixed?")
    return rows[order], X[order]


def fake_embed(u8: np.ndarray, d: int) -> np.ndarray:
    """Model-free stand-in for an encoder (dry runs): colour and texture histograms of the image's
    centre, through a fixed random projection.

    Deterministic, little changed by small shifts (overlapping crops give similar vectors) but
    different between tissue regions, so provenance and alignment code can be tested end to end
    without GPUs or gated weights.
    """
    b, h, w, _ = u8.shape
    c = u8[:, h // 8:h - h // 8, w // 8:w - w // 8].astype(np.int64)
    q = c // 32                                                          # 8 levels per channel
    col = q[..., 0] * 64 + q[..., 1] * 8 + q[..., 2]
    g = c.mean(-1)
    grad = np.minimum((np.abs(np.diff(g, axis=1))[:, :, :-1] + np.abs(np.diff(g, axis=2))[:, :-1, :]) // 8, 15).astype(np.int64)
    feats = []
    for k in range(b):
        hc = np.bincount(col[k].ravel(), minlength=512).astype(np.float64)
        hg = np.bincount(grad[k].ravel(), minlength=16).astype(np.float64)
        v = np.concatenate([np.log1p(hc / hc.sum() * 1e3), 4 * np.log1p(hg / hg.sum() * 1e3)])
        feats.append(v - v.mean())
    x = np.stack(feats).astype(np.float32)
    P = np.random.default_rng(1234).standard_normal((x.shape[1], d)).astype(np.float32) / np.sqrt(x.shape[1])
    return x @ P


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def weighted_auc(x: np.ndarray, y: np.ndarray, w: np.ndarray | None = None) -> float:
    """AUC of score x for boolean y with optional non-negative weights (ties count one half)."""
    if w is None:
        w = np.ones(len(x))
    u, inv = np.unique(x, return_inverse=True)
    wp = np.bincount(inv, weights=w * y, minlength=len(u))
    wn = np.bincount(inv, weights=w * ~y, minlength=len(u))
    n1, n0 = wp.sum(), wn.sum()
    if n1 <= 0 or n0 <= 0:
        return float("nan")
    below = np.cumsum(wn) - wn
    return float((wp * (below + 0.5 * wn)).sum() / (n1 * n0))


class UnitBootstrap:
    """Bootstrap over units (patients or slides): each draw resamples units with replacement; returns row weights."""

    def __init__(self, units: np.ndarray, n: int, seed: int = 0):
        self.u, self.inv = np.unique(units, return_inverse=True)
        rng = np.random.default_rng(seed)
        self.draws = [np.bincount(rng.integers(0, len(self.u), len(self.u)), minlength=len(self.u)) for _ in range(n)]

    def weights(self):
        for c in self.draws:
            yield c[self.inv].astype(np.float64)

    def ci(self, x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        vals = [weighted_auc(x, y, w) for w in self.weights()]
        vals = [v for v in vals if v == v]
        return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (np.nan, np.nan)
