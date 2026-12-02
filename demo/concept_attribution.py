"""Where inside a tile does a concept come from? Gradient maps of one SAE concept (needs torch + timm).

The SAE scores a concept from the tile's Virchow2 class token: h_c = (cls - b_dec) . W_enc[:, c] + b_enc[c].
Two ways to trace that score back into the tile:

  token  gradient x activation on the patch tokens entering block ``block`` (default -6, the sixth
         from last of 32): one forward and one backward pass, a 16 x 16 map (one value per 14 px input
         patch, about 8 um at 20x). The block was chosen with masking tests (below) on a public slide.
  ig     integrated gradients on the input pixels from a blurred copy of the tile (same colours, no fine
         structure) to the tile: ``steps`` passes, a pixel map, summed over the 16 x 16 patches for tests.

Both are explanations, not measurements: a map can look plausible and still be wrong. ``masking_test``
checks one: blur the tile's highest-scoring patches and see whether the concept drops more than when the
same number of random patches is blurred.

    import concept_attribution as ca
    m = ca.Attributor(ca.load_sae("<demo data folder>/sae_weights.npz"))   # downloads Virchow2 once
    x = m.prepare(tile_pil_256)                       # the 256 px tile, as the embedding saw it
    grid = m.token_map(x, concept)                    # [16, 16], positive = pushes the concept up
    pix = m.ig_map(x, concept)                        # [224, 224]
    m.masking_test(x, concept, grid)                  # {"top": drop, "random": drop, "bottom": drop}
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageFilter

VIRCHOW2 = "hf-hub:paige-ai/Virchow2"
INPUT_PX, PATCH_PX = 224, 14
N_SIDE = INPUT_PX // PATCH_PX            # 16 patches per side


def load_sae(path) -> dict[str, np.ndarray]:
    w = np.load(path)
    return {k: w[k] for k in ("W_enc", "b_enc", "W_dec", "b_dec")}


def default_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


class Attributor:
    def __init__(self, sae: dict[str, np.ndarray], device: str | None = None, block: int = -6):
        import timm
        from timm.layers import SwiGLUPacked

        self.device = device or default_device()
        self.model = timm.create_model(VIRCHOW2, pretrained=True, mlp_layer=SwiGLUPacked,
                                       act_layer=torch.nn.SiLU).eval().requires_grad_(False).to(self.device)
        cfg = self.model.pretrained_cfg
        self.mean = torch.tensor(cfg["mean"]).view(1, 3, 1, 1).to(self.device)
        self.std = torch.tensor(cfg["std"]).view(1, 3, 1, 1).to(self.device)
        self.n_prefix = int(getattr(self.model, "num_prefix_tokens", 5))   # class token + 4 registers
        self.block = block
        self.W_enc = torch.from_numpy(sae["W_enc"]).to(self.device)
        self.b_enc = torch.from_numpy(sae["b_enc"]).to(self.device)
        self.b_dec = torch.from_numpy(sae["b_dec"]).to(self.device)

    # --- input ---------------------------------------------------------------------------
    @staticmethod
    def prepare(tile: Image.Image) -> np.ndarray:
        """The 256 px tile resized to the model input as in picasso.embed (bicubic): uint8 [224, 224, 3]."""
        return np.asarray(tile.convert("RGB").resize((INPUT_PX, INPUT_PX), Image.BICUBIC))

    @staticmethod
    def baseline(x: np.ndarray, radius: float = 6) -> np.ndarray:
        """Blurred copy: keeps the colours (stain, background) and removes cells and fibres."""
        return np.asarray(Image.fromarray(x).filter(ImageFilter.GaussianBlur(radius)))

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        t = torch.from_numpy(np.array(x, copy=True)).to(self.device)
        if t.ndim == 3:
            t = t[None]
        return t.permute(0, 3, 1, 2).float()

    def _norm(self, t255: torch.Tensor) -> torch.Tensor:
        return (t255 / 255 - self.mean) / self.std

    # --- the concept score -----------------------------------------------------------------
    def score(self, x: np.ndarray, concept: int) -> np.ndarray:
        """SAE pre-activation of the concept for one or more uint8 inputs [.., 224, 224, 3]."""
        with torch.inference_mode():
            cls = self.model(self._norm(self._tensor(x)))[:, 0]
            return ((cls - self.b_dec) @ self.W_enc[:, concept] + self.b_enc[concept]).cpu().numpy()

    def token_map(self, x: np.ndarray, concept: int) -> np.ndarray:
        """Gradient x activation of the patch tokens entering block ``self.block``: [16, 16]."""
        store = {}

        def hook(_, inputs):
            t = inputs[0]
            t.retain_grad()
            store["t"] = t

        h = self.model.blocks[self.block].register_forward_pre_hook(hook)
        try:
            with torch.enable_grad():
                inp = self._norm(self._tensor(x)).requires_grad_(True)   # so the hooked tokens get a grad
                cls = self.model(inp)[:, 0]
                s = ((cls - self.b_dec) @ self.W_enc[:, concept] + self.b_enc[concept]).sum()
                s.backward()
        finally:
            h.remove()
        t = store["t"]
        a = (t.grad * t)[0, self.n_prefix:].sum(-1)
        return a.detach().float().cpu().numpy().reshape(N_SIDE, N_SIDE)

    def ig_map(self, x: np.ndarray, concept: int, steps: int = 32, batch: int = 8) -> np.ndarray:
        """Integrated gradients from the blurred baseline: [224, 224] (summed over colour channels)."""
        x1 = self._tensor(x)
        x0 = self._tensor(self.baseline(x))
        total = torch.zeros_like(x1)
        alphas = (torch.arange(steps, device=self.device).float() + 0.5) / steps   # midpoint rule
        for a in alphas.split(batch):
            with torch.enable_grad():
                xi = (x0 + a.view(-1, 1, 1, 1) * (x1 - x0)).requires_grad_(True)
                cls = self.model(self._norm(xi))[:, 0]
                s = ((cls - self.b_dec) @ self.W_enc[:, concept]).sum()
                g, = torch.autograd.grad(s, xi)
            total += g.sum(0, keepdim=True)
        return ((x1 - x0) * total / steps)[0].sum(0).detach().float().cpu().numpy()

    # --- checks ------------------------------------------------------------------------------
    @staticmethod
    def to_grid(pix: np.ndarray) -> np.ndarray:
        """Sum a [224, 224] map over the 14 px patches: [16, 16]."""
        return pix.reshape(N_SIDE, PATCH_PX, N_SIDE, PATCH_PX).sum((1, 3))

    def masking_test(self, x: np.ndarray, concept: int, grid: np.ndarray, frac: float = 0.1,
                     n_random: int = 8, seed: int = 0) -> dict[str, float]:
        """Blur the top / bottom / random ``frac`` of the 16 x 16 patches (blurred copy as filler) and
        return the drop of the concept score as a share of the full tile's score."""
        base = self.baseline(x)
        n = max(1, int(round(frac * N_SIDE * N_SIDE)))
        order = np.argsort(-grid.ravel())
        rng = np.random.default_rng(seed)
        sets = {"top": [order[:n]], "bottom": [order[-n:]],
                "random": [rng.choice(N_SIDE * N_SIDE, n, replace=False) for _ in range(n_random)]}
        imgs, keys = [], []
        for k, ss in sets.items():
            for cells in ss:
                m = np.zeros(N_SIDE * N_SIDE, bool)
                m[cells] = True
                m = np.kron(m.reshape(N_SIDE, N_SIDE), np.ones((PATCH_PX, PATCH_PX), bool))[..., None]
                imgs.append(np.where(m, base, x))
                keys.append(k)
        s0 = float(self.score(x, concept)[0])
        s = np.concatenate([self.score(np.stack(imgs[i:i + 8]), concept) for i in range(0, len(imgs), 8)])
        drops = {k: [(s0 - v) / abs(s0) for kk, v in zip(keys, s) if kk == k] for k in sets}
        out = {k: float(np.mean(v)) for k, v in drops.items()}
        out["random_sd"] = float(np.std(drops["random"]))
        out["random_max"] = float(np.max(drops["random"]))
        out["score"], out["n_patches"], out["n_random"] = s0, n, n_random
        return out


# --- drawing --------------------------------------------------------------------------------
def stain_overlay(tile: Image.Image, grid_or_pix: np.ndarray, color=(63, 208, 180), px: int = 320,
                  tissue: np.ndarray | None = None, clip: float = 99.0, signed: bool = False,
                  color_neg=(214, 76, 160), smooth: bool = False) -> Image.Image:
    """The tile with the attribution map painted on: ``color`` where a patch pushes the concept up and,
    with ``signed``, ``color_neg`` where it pushes it down (otherwise negative values are not drawn).

    Values are divided by the ``clip`` percentile of |map| (one scale for both signs) and drawn with
    opacity linear in that value, one flat square per 14 px input patch (``smooth``: bilinear
    upsampling instead). Background glass is left unpainted when ``tissue`` (bool [h, w]) is given."""
    a = np.asarray(grid_or_pix, np.float32)
    mag = np.abs(a) if signed else np.clip(a, 0, None)
    hi = np.percentile(mag[mag > 0], clip) if (mag > 0).any() else 1.0
    v = np.clip(a / max(hi, 1e-8), -1, 1)
    resample = Image.BILINEAR if smooth else Image.NEAREST

    def up(m):
        return np.asarray(Image.fromarray(m.astype(np.float32), "F").resize((px, px), resample), np.float32)

    pos, neg = up(np.clip(v, 0, None)), up(np.clip(-v, 0, None)) if signed else np.zeros((px, px), np.float32)
    if tissue is not None:
        t = np.asarray(Image.fromarray(tissue.astype(np.uint8) * 255).resize((px, px), Image.BILINEAR)) > 127
        pos, neg = pos * t, neg * t
    base = np.asarray(tile.convert("RGB").resize((px, px), Image.LANCZOS), np.float32)
    ap, an = (0.8 * pos)[..., None], (0.8 * neg)[..., None]
    out = base * (1 - ap - an) + np.array(color, np.float32) * ap + np.array(color_neg, np.float32) * an
    return Image.fromarray(out.clip(0, 255).astype(np.uint8))


def tissue_mask(x: np.ndarray, white: int = 220) -> np.ndarray:
    """Pixels that are not background glass (mean RGB below ``white``), lightly closed."""
    t = x.mean(-1) < white
    im = Image.fromarray(t.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.MinFilter(5))
    return np.asarray(im) > 127
