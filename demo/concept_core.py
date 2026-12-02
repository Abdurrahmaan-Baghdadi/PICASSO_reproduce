"""Shared core of the concept demo (web app and notebook): NumPy + OpenSlide only, no torch.

Reads a demo data folder, kept outside git and copied in separately (see demo/README.md): what
demo/prepare.py wrote (sae_weights.npz, codes.npz, meta.json) and the slide file, and, when present,
concept_ref.npz (demo/concept_reference.py: the colour scale from held-out test tiles),
shifted_codes.npz and shifted_emb.npy (demo/embed_shifted.py: the sub-tile maps) and
descriptions.json (unvalidated concept descriptions and the concept to start on).

What is exact and what is estimated:
  * a tile's concepts and activations are the SAE's output for the tile's TRIDENT Virchow2 class
    token (top k of d_sae, no clamping, as in training); the tile-level heatmaps show exactly these;
  * the sub-tile maps (fine_map) are estimates built from re-embedded shifted tiles; see there.

    from concept_core import ConceptDemo
    demo = ConceptDemo("/path/to/demo_data")
    i = demo.tile_at(x, y)                         # tile under a level-0 point
    demo.top_concepts(i)                           # [(concept, activation), ...]
    c = demo.top_concepts(i)[0][0]
    demo.concept_top_tiles(c)                      # tiles of this slide where it fires most
    demo.heatmap(c)                                # whole-slide overlay
    demo.zoom_heatmap(c, i)                        # close-up of the 15 x 15 tiles around tile i
"""
from __future__ import annotations

import json, pathlib

import numpy as np
import openslide
from PIL import Image

COLOR = (63, 208, 180)          # concept overlays
COLOR_NEG = (214, 76, 160)      # signed maps: evidence against the concept
ALPHA0, ALPHA1 = 0.10, 0.55     # overlay opacity = ALPHA0 + ALPHA1 * value (value = activation / scale, in [0, 1])


def colorbar(width: int = 360, label: str = "", ticks=((0, "0"), (0.5, "0.5"), (1.0, "1")),
             color=COLOR, height: int = 18, off_note: str = "") -> Image.Image:
    """Legend strip for an overlay whose opacity rises linearly from 0 to 1 (values >= 1 are clipped)."""
    from PIL import ImageDraw
    pad, top = 10, 4
    im = Image.new("RGB", (width, height + 40), "white")
    ramp = np.linspace(0, 1, width - 2 * pad)
    grey = np.full((height, len(ramp), 3), 200, np.float32)
    alpha = (ALPHA0 + ALPHA1 * ramp)[None, :, None]
    strip = grey * (1 - alpha) + np.array(color, np.float32) * alpha
    im.paste(Image.fromarray(strip.astype(np.uint8)), (pad, top))
    d = ImageDraw.Draw(im)
    for t, text in ticks:
        x = pad + t * (len(ramp) - 1)
        d.line((x, top + height, x, top + height + 4), fill=(60, 60, 60))
        d.text((min(max(x - 3 * len(text), 0), width - 6 * len(text)), top + height + 5), text, fill=(30, 30, 30))
    d.text((pad, top + height + 20), (label + ("  " + off_note if off_note else ""))[:110], fill=(30, 30, 30))
    return im


def draw_marker(im: Image.Image, xy, tile: int, scale: float, color=(242, 193, 78)) -> None:
    """Bold gold box with crosshair ticks around one tile, visible at thumbnail size."""
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    s = tile * scale
    cx, cy = xy[0] * scale + s / 2, xy[1] * scale + s / 2
    r = max(9, s)
    d.rectangle((cx - r, cy - r, cx + r, cy + r), outline=color, width=4)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        d.line((cx + dx * (r + 4), cy + dy * (r + 4), cx + dx * (r + 18), cy + dy * (r + 18)), fill=color, width=4)


class ConceptDemo:
    def __init__(self, cache_dir, thumb_px: int = 1000):
        d = pathlib.Path(cache_dir)
        self.meta = json.loads((d / "meta.json").read_text())
        w = np.load(d / "sae_weights.npz")
        self.W_enc, self.b_enc, self.W_dec, self.b_dec = w["W_enc"], w["b_enc"], w["W_dec"], w["b_dec"]
        c = np.load(d / "codes.npz")
        self.coords, self.idx, self.val = c["coords"], c["idx"], c["val"]
        self.x = c["x"]                                    # embeddings (float16), for live encoding
        self.k = int(self.meta["top_k"])
        self.tile = int(self.meta["tile_l0"])
        slide = pathlib.Path(self.meta["slide"])
        if not slide.exists() and (d / slide.name).exists():   # the slide copied into the data folder
            slide = d / slide.name
        self.slide = openslide.OpenSlide(str(slide))
        self.W, self.H = self.slide.dimensions
        self.thumb = self.slide.get_thumbnail((thumb_px, thumb_px)).convert("RGB")
        self.scale_px = self.thumb.width / self.W             # thumbnail px per level-0 px
        self._by_xy = {(int(x), int(y)): i for i, (x, y) in enumerate(self.coords)}
        # share of this slide's tiles on which each concept is active (for "hide common concepts")
        self.freq = np.bincount(self.idx.ravel(), minlength=int(self.meta["d_sae"])) / len(self.coords)
        # optional colour-scale reference from held-out test tiles (demo/concept_reference.py)
        self.ref = None
        if (d / "concept_ref.npz").exists():
            r = np.load(d / "concept_ref.npz")
            if str(r["sae_name"]) in self.meta["sae"]:
                self.ref = {"p99": r["p99_on"], "p50": r["p50_on"], "freq": r["freq"], "n_on": r["n_on"],
                            "n_tiles": int(r["n_tiles"]), "source": str(r["source"])}
        # optional unvalidated concept descriptions (descriptions.json), only for the SAE they were written for
        self.desc = {"concepts": {}, "sources": {}}
        if (d / "descriptions.json").exists():
            j = json.loads((d / "descriptions.json").read_text())
            if j.get("sae") and j["sae"] in self.meta["sae"]:
                self.desc = j
        # optional finer maps: codes of the slide re-embedded on shifted grids (demo/embed_shifted.py)
        self.fine, self._fine_maps, self._heldout = None, {}, {}
        if (d / "shifted_codes.npz").exists():
            z = np.load(d / "shifted_codes.npz")
            if int(z["tile_l0"]) != self.tile:
                raise ValueError(f"shifted_codes.npz has tiles of {int(z['tile_l0'])} px, the cache {self.tile}")
            self.fine = {"frac": int(z["frac"]), "coords": z["coords"], "idx": z["idx"], "val": z["val"],
                         "n_grid0": len(z["coords"]) // int(z["frac"]) ** 2, "emb": None}
            if (d / "shifted_emb.npy").exists():       # embeddings of every shifted tile: uncensored scores
                e = np.load(d / "shifted_emb.npy", mmap_mode="r")
                if len(e) == len(z["coords"]):
                    self.fine["emb"] = e

    # --- the SAE, in NumPy ---------------------------------------------------------------
    def encode(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Top-k concepts of one embedding: (concept ids, activations), strongest first."""
        h = (x.astype(np.float32) - self.b_dec) @ self.W_enc + self.b_enc
        j = np.argpartition(-h, self.k)[: self.k]
        j = j[np.argsort(-h[j])]
        return j, h[j]

    def decode(self, ids: np.ndarray, vals: np.ndarray) -> np.ndarray:
        return vals @ self.W_dec[ids] + self.b_dec

    def rebuild_cosine(self, i: int) -> float:
        """Cosine similarity between tile i's embedding and its rebuild from k concepts."""
        x = self.x[i].astype(np.float32)
        xh = self.decode(self.idx[i], self.val[i])
        return float(x @ xh / (np.linalg.norm(x) * np.linalg.norm(xh)))

    def pre_score(self, i: int, concept: int) -> float:
        """The concept's encoder score on tile i before the top-k selection: (x - b_dec) . W_enc[:, c] + b_enc[c]."""
        x = self.x[i].astype(np.float32)
        return float((x - self.b_dec) @ self.W_enc[:, concept] + self.b_enc[concept])

    def kth_value(self, i: int) -> float:
        """Tile i's k-th largest score: a concept is active on the tile only if its score reaches this."""
        return float(self.val[i, -1])

    # --- colour scale ----------------------------------------------------------------------
    def scale(self, concept: int, mode: str = "auto") -> tuple[float, str]:
        """(value drawn at full strength, its description). ``mode``: "ref" = 99th percentile of the
        concept's activation on held-out test tiles where it is active (concept_ref.npz); "slide" = the
        same percentile on this slide; "auto" = ref when available for this concept, else slide."""
        if mode in ("auto", "ref") and self.ref is not None and np.isfinite(self.ref["p99"][concept]):
            return float(self.ref["p99"][concept]), (
                f"activation / {self.ref['p99'][concept]:.2f} (99th percentile where active, "
                f"{self.ref['n_tiles']:,} held-out test tiles)")
        if mode == "ref":
            raise ValueError(f"no test-set reference for concept {concept}")
        a = self.activation(concept)
        on = a[a > 0]
        v = float(np.percentile(on, 99)) if on.size else 1.0
        return v, f"activation / {v:.2f} (99th percentile where active, this slide only)"

    def test_frequency(self, concept: int) -> float | None:
        return float(self.ref["freq"][concept]) if self.ref is not None else None

    # --- tiles ---------------------------------------------------------------------------
    def tile_at(self, x0: float, y0: float) -> int | None:
        """Index of the tile containing level-0 point (x0, y0), or None if it is not tissue."""
        gx = int(x0 // self.tile * self.tile)
        gy = int(y0 // self.tile * self.tile)
        hit = self._by_xy.get((gx, gy))
        if hit is not None:
            return hit
        # tiles may sit on a grid offset from (0, 0): fall back to the nearest tile centre
        cx, cy = self.coords[:, 0] + self.tile / 2, self.coords[:, 1] + self.tile / 2
        j = int(np.argmin((cx - x0) ** 2 + (cy - y0) ** 2))
        return j if abs(cx[j] - x0) <= self.tile / 2 and abs(cy[j] - y0) <= self.tile / 2 else None

    def tile_from_thumb(self, tx: float, ty: float) -> int | None:
        return self.tile_at(tx / self.scale_px, ty / self.scale_px)

    def tile_image(self, i: int, px: int = 256) -> Image.Image:
        x, y = self.coords[i]
        im = self.slide.read_region((int(x), int(y)), 0, (self.tile, self.tile)).convert("RGB")
        return im.resize((px, px), Image.LANCZOS)

    # --- concepts ------------------------------------------------------------------------
    def top_concepts(self, i: int, n: int = 5, max_freq: float | None = None) -> list[tuple[int, float]]:
        """Tile i's strongest concepts. ``max_freq`` (e.g. 0.5) skips concepts active on more than
        that share of this slide's tiles: broad background concepts that top almost every tile."""
        out = [(int(c), float(v)) for c, v in zip(self.idx[i], self.val[i])
               if max_freq is None or self.freq[c] <= max_freq]
        return out[:n]

    def best_tile(self, concept: int) -> int:
        """The tile of this slide where a concept fires most."""
        return int(np.argmax(self.activation(concept)))

    def activation(self, concept: int) -> np.ndarray:
        """Activation of one concept on every tile of the slide (0 where it is not in the top k)."""
        a = np.zeros(len(self.coords), np.float32)
        rows, cols = np.nonzero(self.idx == concept)
        a[rows] = self.val[rows, cols]
        return a

    def concept_top_tiles(self, concept: int, n: int = 8, exclude: int | None = None) -> list[int]:
        a = self.activation(concept)
        if exclude is not None:
            a[exclude] = 0
        order = np.argsort(-a)[:n]
        return [int(i) for i in order if a[i] > 0]

    def frequency(self, concept: int) -> float:
        """Share of this slide's tiles on which the concept is active."""
        return float(self.freq[concept])

    @staticmethod
    def _alpha(v: np.ndarray) -> np.ndarray:
        """Overlay opacity (0..255) for scaled values v in [0, 1]: linear, matching ``colorbar``."""
        return (255 * (ALPHA0 + ALPHA1 * np.clip(v, 0, 1))).astype(np.uint8)

    def heatmap(self, concept: int, color=COLOR, mark: int | None = None, scale: str = "auto") -> Image.Image:
        """Slide thumbnail with the concept's activation painted over each tile where it is active.

        Opacity is linear in activation / ``self.scale(concept, scale)`` (clipped at 1); tiles where the
        concept is not among the top k are left unpainted. ``mark`` outlines one tile."""
        a = self.activation(concept)
        norm, _ = self.scale(concept, scale)
        v = np.clip(a / norm, 0, 1)
        over = np.zeros((self.thumb.height, self.thumb.width, 4), np.uint8)
        s = max(1, int(np.ceil(self.tile * self.scale_px)))
        grow = 1 if (a > 0).mean() < 0.2 else 0              # rare concepts: draw spots 1 px larger
        alpha = self._alpha(v)
        for (x, y), act, al in zip(self.coords, a, alpha):
            if act > 0:
                x0, y0 = int(x * self.scale_px) - grow, int(y * self.scale_px) - grow
                over[max(0, y0):y0 + s + 2 * grow, max(0, x0):x0 + s + 2 * grow] = (*color, al)
        base = self.thumb.convert("L").convert("RGBA")          # grey slide, coloured concept
        out = Image.alpha_composite(base, Image.fromarray(over, "RGBA")).convert("RGB")
        if mark is not None:
            draw_marker(out, self.coords[mark], self.tile, self.scale_px)
        return out

    # --- finer maps (shifted grids): estimates, not SAE outputs ----------------------------
    # embed_shifted.py re-embeds the slide with the tile grid shifted by 1/frac of a tile in x and y
    # (frac^2 grids of ordinary full tiles). Every shifted window covers frac x frac cells and every
    # cell lies in frac^2 windows; each window has one value. Two ways to give the cells values:
    #   "average"      each cell = mean of the windows that cover it (no further assumption; blurs a
    #                  concept over about one tile around where it is);
    #   "deconvolved"  non-negative cell values whose window means best reproduce every window
    #                  (Richardson-Lucy, FINE_ITERS iterations). Assumes a window's value is the mean
    #                  of its cells, which a ViT + top-k SAE does not guarantee.
    # Window values: "codes" = the SAE output (0 where the concept is not in the window's top k, so
    # weak presence is censored to 0); "scores" = the encoder score before top-k, clipped at 0 (needs
    # shifted_emb.npy). Cells holding almost no tissue are left empty. ``heldout_check`` measures how
    # well each estimate predicts a shifted grid that was left out.
    FINE_ITERS = 60
    TISSUE_MIN = 0.15            # cells with less tissue than this share are left empty
    FINE_METHODS = ("average", "deconvolved")
    FINE_DRAW_MIN = 0.05         # cells below 5% of the colour-scale reference are not drawn

    @staticmethod
    def _box(u: np.ndarray, f: int) -> np.ndarray:
        """Sum of every f x f block: entry (r, c) = sum of u[r:r+f, c:c+f]."""
        c = np.pad(u, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return c[f:, f:] - c[:-f, f:] - c[f:, :-f] + c[:-f, :-f]

    def _box_t(self, v: np.ndarray, f: int) -> np.ndarray:
        """Adjoint of _box: entry (r, c) = sum of the blocks that contain cell (r, c)."""
        return self._box(np.pad(v, ((f - 1, f - 1), (f - 1, f - 1))), f)

    def _fine_grid(self):
        """Window grid (cell units), window mask, grid id per window, and tissue share per cell; computed once."""
        if not hasattr(self, "_fg"):
            F, fr = self.fine, self.fine["frac"]
            cell = self.tile // fr
            gx0, gy0 = (int(v) for v in F["coords"].min(0))
            cx = (F["coords"][:, 0] - gx0) // cell
            cy = (F["coords"][:, 1] - gy0) // cell
            mask = np.zeros((int(cy.max()) + 1, int(cx.max()) + 1))
            mask[cy, cx] = 1
            # which of the frac^2 grids each window belongs to, with the unshifted grid (the first
            # n_grid0 windows) as (0, 0)
            ux, uy = int(cx[0]) % fr, int(cy[0]) % fr
            gid = ((cy - uy) % fr) * fr + (cx - ux) % fr
            H, W = mask.shape[0] + fr - 1, mask.shape[1] + fr - 1
            lvl = self.slide.get_best_level_for_downsample(cell / 4)
            ds = self.slide.level_downsamples[lvl]
            w0, h0 = self.slide.level_dimensions[lvl]
            tis = (np.asarray(self.slide.read_region((0, 0), lvl, (w0, h0)).convert("RGB")).mean(2) < 220)
            xs = np.clip(((gx0 + np.arange(W + 1) * cell) / ds).astype(int), 0, w0)
            ys = np.clip(((gy0 + np.arange(H + 1) * cell) / ds).astype(int), 0, h0)
            csum = np.pad(tis, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
            area = np.outer(np.diff(ys), np.diff(xs))
            tot = csum[ys[1:]][:, xs[1:]] - csum[ys[:-1]][:, xs[1:]] - csum[ys[1:]][:, xs[:-1]] + csum[ys[:-1]][:, xs[:-1]]
            share = np.where(area > 0, tot / np.maximum(area, 1), 0)
            self._fg = {"cx": cx, "cy": cy, "gid": gid, "mask": mask, "keep": share >= self.TISSUE_MIN,
                        "origin": (gx0, gy0), "cell": cell}
        return self._fg

    def window_values(self, concept: int, values: str = "codes") -> np.ndarray:
        """One value per shifted window: the SAE activation ("codes", 0 when not in the window's top k)
        or the encoder score before top-k clipped at 0 ("scores", needs shifted_emb.npy)."""
        F = self.fine
        if values == "scores":
            if F["emb"] is None:
                raise ValueError("pre-top-k scores need shifted_emb.npy (demo/embed_shifted.py --save-emb)")
            w = self.W_enc[:, concept]
            s = np.empty(len(F["emb"]), np.float32)
            for i in range(0, len(s), 65536):
                e = np.asarray(F["emb"][i:i + 65536], np.float32)
                s[i:i + 65536] = (e - self.b_dec) @ w + self.b_enc[concept]
            return np.clip(s, 0, None)
        return np.where(F["idx"] == concept, F["val"], 0).sum(1).astype(np.float32)

    def _estimate(self, A: np.ndarray, mask: np.ndarray, method: str) -> np.ndarray:
        """Cell values from window values A on the windows in ``mask`` (see the section comment)."""
        g, fr = self._fine_grid(), self.fine["frac"]
        norm = self._box_t(mask, fr)                             # windows per cell
        cov = (norm > 0) & g["keep"]
        u = np.where(cov, self._box_t(A * mask, fr) / np.maximum(norm, 1), 0)
        if method == "deconvolved":
            u = u + 1e-6 * cov
            for _ in range(self.FINE_ITERS):
                pred = self._box(u, fr) / (fr * fr)              # each window = mean of its cells
                ratio = np.where(mask > 0, A / np.maximum(pred, 1e-9), 0)
                u = u * self._box_t(ratio, fr) / np.maximum(norm, 1) * cov
        elif method != "average":
            raise ValueError(f"method {method!r}: one of {self.FINE_METHODS}")
        return u.astype(np.float32)

    def _window_grid(self, concept: int, values: str) -> np.ndarray:
        g = self._fine_grid()
        A = np.zeros_like(g["mask"])
        A[g["cy"], g["cx"]] = self.window_values(concept, values)
        return A

    def fine_map(self, concept: int, method: str = "average", values: str = "codes"
                 ) -> tuple[np.ndarray, tuple[int, int], int]:
        """Estimated value per (tile / frac) cell (see the section comment).
        Returns (map [rows, cols], level-0 origin of cell (0, 0), cell size in level-0 px)."""
        key = (concept, method, values)
        if key not in self._fine_maps:
            g = self._fine_grid()
            u = self._estimate(self._window_grid(concept, values), g["mask"], method)
            if len(self._fine_maps) >= 12:                       # keep the last few maps
                self._fine_maps.pop(next(iter(self._fine_maps)))
            self._fine_maps[key] = (u, g["origin"], g["cell"])
        return self._fine_maps[key]

    def heldout_check(self, concept: int, values: str = "codes") -> dict:
        """How well do the sub-tile estimates predict a shifted grid they did not see?

        The grid shifted by half a tile in x and y is left out. Cell maps are estimated from the other
        frac^2 - 1 grids ("average", "deconvolved") and from the unshifted grid alone ("tile_grid": what
        the plain tile-level map knows), then used to predict the left-out windows (each = mean of its
        cells). Returns Pearson r and mean absolute error over the left-out windows, with the number of
        windows and how many of them have the concept on."""
        key = (concept, values)
        if key in self._heldout:
            return self._heldout[key]
        g, fr = self._fine_grid(), self.fine["frac"]
        A = self._window_grid(concept, values)
        held_id = (fr // 2) * fr + fr // 2
        gid = np.full(g["mask"].shape, -1)
        gid[g["cy"], g["cx"]] = g["gid"]
        held = (gid == held_id)
        y = A[held]
        out = {"held_out_grid": f"shift ({fr // 2}/{fr}, {fr // 2}/{fr}) tile", "n_windows": int(held.sum()),
               "n_on": int((y > 0).sum()), "values": values}
        for name, train, method in (("tile_grid", gid == 0, "average"),
                                    ("average", (gid >= 0) & ~held, "average"),
                                    ("deconvolved", (gid >= 0) & ~held, "deconvolved")):
            u = self._estimate(A, train.astype(float), method)
            pred = (self._box(u, fr) / (fr * fr))[held]
            r = float(np.corrcoef(pred, y)[0, 1]) if y.std() > 0 and pred.std() > 0 else float("nan")
            out[name] = {"r": r, "mae": float(np.abs(pred - y).mean())}
        self._heldout[key] = out
        return out

    def _fine_overlay(self, concept: int, x0: int, y0: int, span: int, out_px: int, color,
                      method: str = "average", values: str = "codes", norm: float | None = None) -> Image.Image:
        """RGBA overlay of the fine map over the level-0 square (x0, y0, span), out_px wide.

        The shifted grids may come from another tiling of the slide (e.g. TRIDENT run with other
        tissue settings), so cells need not line up with (x0, y0): the overlay is drawn one cell
        larger and cropped at the exact level-0 offset."""
        m, (gx0, gy0), cell = self.fine_map(concept, method, values)
        if norm is None:
            norm, _ = self.scale(concept)
        n = -(-span // cell) + 1                                 # cells needed, plus one for the offset
        r0, c0 = (y0 - gy0) // cell, (x0 - gx0) // cell           # cell holding (x0, y0); floor division
        sub = np.zeros((n, n), np.float32)
        rs = slice(max(r0, 0), max(min(r0 + n, m.shape[0]), 0))
        cs = slice(max(c0, 0), max(min(c0 + n, m.shape[1]), 0))
        if rs.stop > rs.start and cs.stop > cs.start:
            sub[rs.start - r0:rs.stop - r0, cs.start - c0:cs.stop - c0] = m[rs, cs]
        v = np.clip(sub / norm, 0, 1)
        rgba = np.zeros((n, n, 4), np.uint8)
        rgba[..., :3] = color
        rgba[..., 3] = np.where(v >= self.FINE_DRAW_MIN, self._alpha(v), 0)   # same opacity scale as the tile maps
        k = out_px / span                                        # output px per level-0 px
        big = Image.fromarray(rgba, "RGBA").resize((round(n * cell * k), round(n * cell * k)), Image.NEAREST)
        ox, oy = round((x0 - gx0 - c0 * cell) * k), round((y0 - gy0 - r0 * cell) * k)
        return big.crop((ox, oy, ox + out_px, oy + out_px))

    def tile_inside(self, concept: int, i: int, px: int = 320, color=COLOR, method: str = "average",
                    values: str = "codes", scale: str = "auto") -> Image.Image | None:
        """Tile i with the fine map inside it (about frac x frac cells), or None without shifted codes."""
        if self.fine is None:
            return None
        from PIL import ImageDraw
        x, y = (int(v) for v in self.coords[i])
        base = self.tile_image(i, px).convert("RGBA")
        norm, _ = self.scale(concept, scale)
        over = self._fine_overlay(concept, x, y, self.tile, px, color, method, values, norm)
        out = Image.alpha_composite(base, over).convert("RGB")
        _, (gx0, gy0), cell = self.fine_map(concept, method, values)
        d, k = ImageDraw.Draw(out), px / self.tile
        for j in range(self.fine["frac"] + 1):                   # faint lines on the real cell borders
            lx = (j * cell - (x - gx0) % cell) * k
            ly = (j * cell - (y - gy0) % cell) * k
            if 0 < lx < px:
                d.line((lx, 0, lx, px), fill=(255, 255, 255), width=1)
            if 0 < ly < px:
                d.line((0, ly, px, ly), fill=(255, 255, 255), width=1)
        return out

    def zoom_heatmap(self, concept: int, center: int, radius: int = 7, px: int = 48, color=COLOR,
                     scale: str = "auto", fine: tuple[str, str] | None = None) -> Image.Image:
        """Close-up of the (2 radius + 1)^2 tiles around ``center``, each tile ``px`` pixels wide,
        tinted by the concept's activation (same scale as ``heatmap``); the centre tile is outlined.

        Tiles where the concept is active get a coloured fill and border, so single tiles are
        visible here even when they are a speck on the whole-slide heatmap. ``fine=(method, values)``
        draws the sub-tile estimate (``fine_map``) instead of the exact tile-level activations."""
        from PIL import ImageDraw
        a = self.activation(concept)
        norm, _ = self.scale(concept, scale)
        x0, y0 = self._zoom_origin(center, radius)
        n = 2 * radius + 1
        span = n * self.tile                                     # level-0 px across the close-up
        level = self.slide.get_best_level_for_downsample(self.tile / px)
        ds = self.slide.level_downsamples[level]
        region = self.slide.read_region((x0, y0), level, (int(span / ds), int(span / ds)))
        base = Image.alpha_composite(Image.new("RGBA", region.size, "white"), region)   # off-slide = white
        base = base.resize((n * px, n * px), Image.LANCZOS)
        f = px / self.tile                                       # close-up px per level-0 px
        if fine is not None and self.fine is not None:
            over = self._fine_overlay(concept, x0, y0, span, n * px, color, fine[0], fine[1], norm)
            out = Image.alpha_composite(base, over).convert("RGB")
            d = ImageDraw.Draw(out)
            cx, cy = (self.coords[center, 0] - x0) * f, (self.coords[center, 1] - y0) * f
            d.rectangle((cx - 2, cy - 2, cx + px + 1, cy + px + 1), outline=(242, 193, 78), width=4)
            return out
        over = Image.new("RGBA", base.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(over)
        near = np.flatnonzero((self.coords[:, 0] >= x0) & (self.coords[:, 0] < x0 + span)
                              & (self.coords[:, 1] >= y0) & (self.coords[:, 1] < y0 + span))
        for t in near:
            if a[t] <= 0:
                continue
            v = min(a[t] / norm, 1.0)
            bx, by = (self.coords[t, 0] - x0) * f, (self.coords[t, 1] - y0) * f
            d.rectangle((bx, by, bx + px - 1, by + px - 1), fill=(*color, int(self._alpha(np.array(v)))),
                        outline=(*color, 255), width=1)
        out = Image.alpha_composite(base, over).convert("RGB")
        d = ImageDraw.Draw(out)
        cx, cy = (self.coords[center, 0] - x0) * f, (self.coords[center, 1] - y0) * f
        d.rectangle((cx - 2, cy - 2, cx + px + 1, cy + px + 1), outline=(242, 193, 78), width=4)
        return out

    def _zoom_origin(self, center: int, radius: int) -> tuple[int, int]:
        x, y = self.coords[center]
        return int(x) - radius * self.tile, int(y) - radius * self.tile

    def tile_from_zoom(self, center: int, zx: float, zy: float, radius: int = 7, px: int = 48) -> int | None:
        """Tile under a click at (zx, zy) on ``zoom_heatmap(..., center, radius, px)``."""
        x0, y0 = self._zoom_origin(center, radius)
        return self.tile_at(x0 + zx * self.tile / px, y0 + zy * self.tile / px)

    def slide_marked(self, i: int) -> Image.Image:
        im = self.thumb.copy()
        draw_marker(im, self.coords[i], self.tile, self.scale_px)
        return im

    def named(self) -> dict[int, str]:
        """Described concepts from descriptions.json (empty without it, or if written for another SAE)."""
        return {int(c): v["text"] for c, v in self.desc["concepts"].items()}

    @property
    def start_concept(self) -> int | None:
        """The concept to open on (descriptions.json "start_concept"), if it is active on this slide."""
        c = self.desc.get("start_concept")
        return int(c) if c is not None and self.frequency(int(c)) > 0 else None

    def name(self, concept: int) -> str:
        n = self.named().get(concept)
        return f"{n} (#{concept})" if n else f"Concept #{concept}"

    def description(self, concept: int) -> tuple[str, str] | None:
        """(unvalidated description, where it came from) for a named concept of this SAE, else None."""
        v = self.desc["concepts"].get(str(concept))
        return (v["text"], self.desc["sources"].get(v.get("source"), v.get("source", "not given"))) if v else None

    def label(self, concept: int, show_description: bool = True) -> str:
        """Concept ID first; the description, when shown, marked as unvalidated."""
        dsc = self.description(concept) if show_description else None
        return f"#{concept} — {dsc[0]} [unvalidated]" if dsc else f"#{concept}"
