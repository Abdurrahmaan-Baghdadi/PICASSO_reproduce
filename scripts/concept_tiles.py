"""Top-activating test tiles of SAE concepts: the concept examples of the paper.

Takes one SAE per encoder (default: the lowest-seed ``main`` run of the first two encoders of the
table) on the same test tiles as scripts/compare_saes.py (same ``--n-rows`` draw), matches their
concepts both ways, and lists candidates:

  shared   concepts of A whose best match in B has r >= --shared-r (highest r first), next to that match
  only A   concepts of A whose best match in B has r < --unique-r (most frequent first); only B likewise.
           --unique-max-freq keeps them as rare as the shared ones: the most frequent concepts are broad,
           so without a cap these lists show generic tissue next to specific shared concepts.

For each candidate, the --per-concept tiles with the highest activation (at most --per-slide per
slide) are read from their slide files (``path`` of tiles/slides_summary.parquet; fill it in with
scripts/add_slide_paths.py) and written to --out:

  index.html               every candidate: tile grid, frequency, best match, projects of its tiles
  grids/<run>_<concept>.jpg
  concepts.csv             one row per tile: kind, run, concept, freq, match, r, rank, slide, project, x, y, activation
  figure.jpg               rows for the paper: --figure (default: 2 shared, 1 only-A, 1 only-B)

Pick the concepts in index.html, then rerun with e.g. ``--figure shared:812 shared:77 a:3051 b:19940``
(concept ids of A for shared rows). Activations and matches are cached in --out, so reruns skip the GPU.

    python scripts/concept_tiles.py ablations/sae_brain.tsv --device cuda
"""
import argparse, html, os, pathlib, sys

import numpy as np
import polars as pl
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from compare_saes import encode, match, read_table   # noqa: E402
from picasso.emb2img.pairs import TileItems            # noqa: E402
from picasso.loader import EmbeddingStore              # noqa: E402


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("table", type=pathlib.Path)
    p.add_argument("--data-root", type=pathlib.Path, default=pathlib.Path(os.environ.get("DATA_ROOT", "data")))
    p.add_argument("--output-root", type=pathlib.Path, default=pathlib.Path(os.environ.get("OUTPUT_ROOT", "outputs")))
    p.add_argument("--out", type=pathlib.Path, default=None, help="default: <output-root>/concepts/<table name>")
    p.add_argument("--runs", nargs=2, metavar=("A", "B"), help="run names of the two SAEs (default: see above)")
    p.add_argument("--n-rows", type=int, default=200_000, help="test tiles searched (as compare_saes.py)")
    p.add_argument("--min-freq", type=float, default=1e-3, help="concepts rarer than this are not candidates")
    p.add_argument("--shared-r", type=float, default=0.7)
    p.add_argument("--unique-r", type=float, default=0.3)
    p.add_argument("--unique-max-freq", type=float, default=None,
                   help="encoder-only candidates fire on at most this fraction of tiles (e.g. 0.02; default: no cap)")
    p.add_argument("--n-candidates", type=int, default=12, help="per list")
    p.add_argument("--per-concept", type=int, default=12, help="tiles per concept")
    p.add_argument("--per-slide", type=int, default=2, help="at most this many tiles of one slide per concept")
    p.add_argument("--min-tiles", type=int, default=None,
                   help="candidates need this many tiles with a slide file (default: 2 x --figure-tiles)")
    p.add_argument("--tile-size", type=int, default=192, help="pixels per tile in the grids")
    p.add_argument("--figure", nargs="*", default=None, help="figure rows: shared:<A concept> | a:<concept> | b:<concept>")
    p.add_argument("--figure-tiles", type=int, default=4, help="tiles per concept in a figure row")
    p.add_argument("--workers", type=int, default=8, help="processes reading slides")
    p.add_argument("--batch-size", type=int, default=8192)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    a.min_tiles = min(a.per_concept, a.min_tiles if a.min_tiles is not None else 2 * a.figure_tiles)
    return a


def pick_runs(a) -> list[dict]:
    rows = read_table(a.table)
    if a.runs:
        by_name = {r["run_name"]: r for r in rows}
        missing = [n for n in a.runs if n not in by_name]
        if missing:
            raise SystemExit(f"not in {a.table}: {', '.join(missing)}")
        return [by_name[n] for n in a.runs]
    main = [r for r in rows if "main" in r["groups"]
            and (a.output_root / "sae" / r["run_name"] / "sae.pt").exists()]
    encoders = list(dict.fromkeys(r["encoder"] for r in main))
    if len(encoders) < 2:
        raise SystemExit(f"need finished main runs of two encoders, found {encoders}; or pass --runs A B")
    return [min((r for r in main if r["encoder"] == e), key=lambda r: int(r["seed"])) for e in encoders[:2]]


def test_index(a, run: dict) -> pl.DataFrame:
    return pl.read_parquet(a.data_root / "store" / run["store"] / f"{run['field']}_test.index.parquet")


def codes_and_matches(a, runs, rows, out):
    """TopK codes of both SAEs on ``rows`` and the best match of every concept in the other SAE."""
    cache = out / "cache.npz"
    names = np.array([r["run_name"] for r in runs])
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["names"], names) and np.array_equal(z["rows"], rows) and float(z["min_freq"]) == a.min_freq:
            print(f"activations and matches from {cache}")
            codes = [(z[f"idx{j}"], z[f"val{j}"], int(z[f"d{j}"])) for j in range(2)]
            per = [pl.read_parquet(out / f"matches_{j}.parquet") for j in range(2)]
            return codes, per
    codes = []
    for r in runs:
        x = EmbeddingStore(a.data_root / "store" / r["store"], r["field"], "test").rows(rows)
        codes.append(encode(r, x, a))
        print(f"encoded {len(rows):,} test tiles with {r['run_name']}")
    per = [match(codes[0], codes[1], a)[1], match(codes[1], codes[0], a)[1]]
    for j in range(2):
        per[j].write_parquet(out / f"matches_{j}.parquet")
    np.savez(cache, names=names, rows=rows, min_freq=a.min_freq,
             **{f"{k}{j}": v for j, c in enumerate(codes) for k, v in zip(("idx", "val", "d"), c)})
    return codes, per


def candidates(per: list[pl.DataFrame], a, n_shown) -> dict[str, pl.DataFrame]:
    """Concept lists: shared (A with its match in B), only A, only B. Columns concept, freq, match, r.
    A concept is listed only if n_shown(side, concept) >= --min-tiles (tiles with a slide file)."""
    ren = lambda df: df.rename({"concept_a": "concept", "freq_a": "freq", "best_b": "match", "corr": "r"})
    ab, ba = ren(per[0]), ren(per[1])
    shared = ab.filter(pl.col("r") >= a.shared_r).sort("r", descending=True).unique("match", keep="first", maintain_order=True)
    cap = a.unique_max_freq if a.unique_max_freq is not None else float("inf")
    only = lambda df: df.filter((pl.col("r") < a.unique_r) & (pl.col("freq") <= cap)).sort("freq", descending=True)
    enough = lambda df, test: df.filter(pl.Series([test(*row) for row in df.select("concept", "match").iter_rows()], dtype=pl.Boolean))
    out = {}
    for key, df, test in (("shared", shared, lambda c, m: n_shown(0, c) >= a.min_tiles and n_shown(1, m) >= a.min_tiles),
                          ("a", only(ab), lambda c, m: n_shown(0, c) >= a.min_tiles),
                          ("b", only(ba), lambda c, m: n_shown(1, c) >= a.min_tiles)):
        kept = []
        for start in range(0, df.height, 4 * a.n_candidates):   # test concepts in chunks until the list is full
            kept.append(enough(df.slice(start, 4 * a.n_candidates), test))
            if sum(k.height for k in kept) >= a.n_candidates:
                break
        out[key] = pl.concat(kept).head(a.n_candidates) if kept else df.head(0)
    return out


def top_tiles(code, concept: int, ok: np.ndarray, slide_of: np.ndarray, a) -> list[tuple[int, float]]:
    """(position in rows, activation) of the most active tiles, at most --per-slide per slide."""
    idx, val, _ = code
    act = np.where(idx == concept, val, 0).sum(1)
    act[~ok] = 0
    picked, per_slide = [], {}
    for i in np.argsort(-act, kind="stable"):
        if act[i] <= 0 or len(picked) == a.per_concept:
            break
        s = slide_of[i]
        if per_slide.get(s, 0) < a.per_slide:
            per_slide[s] = per_slide.get(s, 0) + 1
            picked.append((int(i), float(act[i])))
    return picked


def read_tiles(keys: list[tuple[str, int, int, int]], a) -> dict:
    """(path, x, y, tile_l0) -> uint8 [size, size, 3], read in --workers processes."""
    loader = torch.utils.data.DataLoader(TileItems(keys, 256, a.tile_size), batch_size=16, num_workers=a.workers)
    out = {}
    for px, i in loader:
        for p, j in zip(px.numpy(), i.tolist()):
            out[keys[j]] = p
    return out


def grid(tiles: list[np.ndarray], size: int, cols: int) -> Image.Image:
    rows = max(1, -(-len(tiles) // cols))
    im = Image.new("RGB", (cols * size, rows * size), "white")
    for k, t in enumerate(tiles):
        im.paste(Image.fromarray(t), ((k % cols) * size, (k // cols) * size))
    return im


def figure(rows: list[tuple[str, list[np.ndarray], list[np.ndarray]]], size: int, m: int) -> Image.Image:
    """One labelled row per entry: m tiles | gap | m tiles (a single concept fills both halves)."""
    gap, label_h = size // 4, 18
    w = 2 * m * size + gap
    im = Image.new("RGB", (w, len(rows) * (size + label_h)), "white")
    draw = ImageDraw.Draw(im)
    for k, (label, left, right) in enumerate(rows):
        y = k * (size + label_h)
        draw.text((2, y + 3), label, fill="black")
        for half, tiles in enumerate((left, right)):
            for j, t in enumerate(tiles[:m]):
                im.paste(Image.fromarray(t), (half * (m * size + gap) + j * size, y + label_h))
    return im


def main() -> None:
    a = parse_args()
    runs = pick_runs(a)
    out = a.out or a.output_root / "concepts" / a.table.stem
    (out / "grids").mkdir(parents=True, exist_ok=True)
    enc = [r["encoder"] for r in runs]
    print(f"A = {runs[0]['run_name']}, B = {runs[1]['run_name']} -> {out}")

    ix = [test_index(a, r) for r in runs]
    if not ix[0].select("slide_id", "n").equals(ix[1].select("slide_id", "n")):
        raise SystemExit("the two stores hold different test tiles; they must come from one import_trident.py run")
    ix = ix[0]
    n_test = int(ix["n"].sum())
    rows = np.sort(np.random.default_rng(0).choice(n_test, size=min(a.n_rows, n_test), replace=False))
    pos = np.searchsorted(ix["start"].to_numpy(), rows, side="right") - 1
    slide_of = ix["slide_id"].to_numpy()[pos]
    local = rows - ix["start"].to_numpy()[pos]
    project_of = dict(zip(ix["slide_id"], ix["project"]))

    summary = pl.read_parquet(a.data_root / "tiles" / "slides_summary.parquet")
    path_of = {s: p for s, p in zip(summary["slide_id"], summary["path"]) if p}
    ok = np.array([s in path_of for s in slide_of])
    if not ok.any():
        raise SystemExit("no test slide has a slide file: run scripts/add_slide_paths.py first")
    if not ok.all():
        print(f"{(~ok).sum():,} of {len(ok):,} test tiles have no slide file and are not shown")

    codes, per = codes_and_matches(a, runs, rows, out)
    picked = {}   # (side, concept) -> [(position in rows, activation)]; side 0 = A, 1 = B

    def tiles_for(side, c):
        if (side, c) not in picked:
            picked[(side, c)] = top_tiles(codes[side], c, ok, slide_of, a)
        return picked[(side, c)]

    lists = candidates(per, a, lambda side, c: len(tiles_for(side, c)))
    cap_note = f", active on at most {a.unique_max_freq:.1%} of tiles" if a.unique_max_freq is not None else ""
    print(f"candidates: {lists['shared'].height} shared (r >= {a.shared_r}), {lists['a'].height} only {enc[0]}, "
          f"{lists['b'].height} only {enc[1]} (r < {a.unique_r}{cap_note})")

    # Every concept to show: (side, concept) -> its tiles; side 0 = A, 1 = B.
    info = {}   # (side, concept) -> dict(freq, match, r)
    for side, df in ((0, per[0]), (1, per[1])):
        for c, f, mt, r in df.select("concept_a", "freq_a", "best_b", "corr").iter_rows():
            info[(side, c)] = {"freq": f, "match": mt, "r": r}
    wanted = set()
    for c, mt in lists["shared"].select("concept", "match").iter_rows():
        wanted |= {(0, c), (1, mt)}
    wanted |= {(0, c) for c in lists["a"]["concept"]} | {(1, c) for c in lists["b"]["concept"]}
    fig_rows = a.figure if a.figure is not None else (
        [f"shared:{c}" for c in lists["shared"]["concept"].head(2)]
        + [f"a:{c}" for c in lists["a"]["concept"].head(1)] + [f"b:{c}" for c in lists["b"]["concept"].head(1)])
    fig_spec = []
    for tok in fig_rows:
        kind, _, c = tok.partition(":")
        if kind not in ("shared", "a", "b") or not c.isdigit():
            raise SystemExit(f"--figure entries are shared:<id>, a:<id> or b:<id>, got {tok!r}")
        side = 1 if kind == "b" else 0
        if (side, int(c)) not in info:
            raise SystemExit(f"{tok}: concept {c} is rarer than --min-freq or dead in {runs[side]['run_name']}")
        fig_spec.append((kind, int(c)))
        wanted.add((side, int(c)))
        if kind == "shared":
            wanted.add((1, info[(0, int(c))]["match"]))

    tiles_tbl = {}   # slide -> its tiles.parquet (x, y, tile_l0), read once
    picked = {k: tiles_for(*k) for k in sorted(wanted)}   # only the concepts shown
    for kind, c in fig_spec:
        for side, cc in ([(0, c), (1, info[(0, c)]["match"])] if kind == "shared" else [(1 if kind == "b" else 0, c)]):
            if len(picked[(side, cc)]) < a.min_tiles:
                print(f"warning: {runs[side]['run_name']} #{cc} has only {len(picked[(side, cc)])} tiles with a slide file")
    keys_of = {}
    for (side, c), tl in picked.items():
        for i, _ in tl:
            s = slide_of[i]
            if s not in tiles_tbl:
                tiles_tbl[s] = pl.read_parquet(a.data_root / "tiles" / s / "tiles.parquet").select("x", "y", "tile_l0")
            x, y, t = tiles_tbl[s].row(int(local[i]))
            keys_of[i] = (path_of[s], int(x), int(y), int(t))
    print(f"reading {len(set(keys_of.values())):,} tiles from {len({slide_of[i] for i in keys_of}):,} slides")
    pixels = read_tiles(sorted(set(keys_of.values())), a)
    tiles_of = lambda side, c: [pixels[keys_of[i]] for i, _ in picked[(side, c)]]

    # concepts.csv and the grids
    recs = []
    kind_of = {(0, c): "shared" for c in lists["shared"]["concept"]} | {(1, m): "shared" for m in lists["shared"]["match"]}
    kind_of |= {(0, c): "only " + enc[0] for c in lists["a"]["concept"]} | {(1, c): "only " + enc[1] for c in lists["b"]["concept"]}
    for (side, c), tl in sorted(picked.items()):
        grid(tiles_of(side, c), a.tile_size, 6).save(out / "grids" / f"{runs[side]['run_name']}_{c}.jpg", quality=90)
        d = info[(side, c)]
        for rank, (i, act) in enumerate(tl):
            _, x, y, _ = keys_of[i]
            recs.append({"kind": kind_of.get((side, c), "figure"), "run": runs[side]["run_name"], "concept": c,
                         "freq": d["freq"], "match": d["match"], "r": d["r"], "rank": rank, "slide_id": slide_of[i],
                         "project": project_of[slide_of[i]], "x": x, "y": y, "activation": act})
    pl.DataFrame(recs).write_csv(out / "concepts.csv")

    def projects(side, c):
        ps = [project_of[slide_of[i]] for i, _ in picked[(side, c)]]
        return ", ".join(f"{p} {ps.count(p)}" for p in sorted(set(ps), key=lambda p: -ps.count(p)))

    def card(side, c, extra=""):
        d, name = info[(side, c)], runs[side]["run_name"]
        return (f'<figure><img src="grids/{html.escape(name)}_{c}.jpg" loading="lazy"><figcaption><b>{enc[side]} #{c}</b> '
                f'{extra}active on {d["freq"]:.2%} of tiles; best match in {enc[1 - side]}: #{d["match"]} (r = {d["r"]:.2f})'
                f'<br>top tiles: {html.escape(projects(side, c))}</figcaption></figure>')

    parts = [f"<h2>Shared: r &ge; {a.shared_r}</h2><p>Left {enc[0]}, right its best match in {enc[1]}. "
             f"Figure flag: <code>shared:&lt;{enc[0]} id&gt;</code>.</p>"]
    for c, mt in lists["shared"].select("concept", "match").iter_rows():
        parts.append(f'<div class="pair">{card(0, c)}{card(1, mt)}</div>')
    for side, key in ((0, "a"), (1, "b")):
        parts.append(f"<h2>Only {enc[side]}: best match r &lt; {a.unique_r}{html.escape(cap_note)}</h2>"
                     f"<p>Figure flag: <code>{key}:&lt;id&gt;</code>.</p>")
        parts += [card(side, c) for c in lists[key]["concept"]]
    (out / "index.html").write_text(
        "<!doctype html><meta charset=utf-8><title>Concept tiles</title><style>body{font:14px sans-serif;margin:16px;max-width:1500px}"
        "img{width:100%;max-width:720px}figure{display:inline-block;width:720px;max-width:100%;margin:8px;vertical-align:top}"
        ".pair{display:flex;flex-wrap:wrap}</style>"
        f"<h1>Top-activating test tiles</h1><p>A = {html.escape(runs[0]['run_name'])}, B = {html.escape(runs[1]['run_name'])}; "
        f"{len(rows):,} test tiles; at most {a.per_slide} tiles per slide.</p>" + "".join(parts))

    # figure.jpg
    m, rows_fig = a.figure_tiles, []
    for kind, c in fig_spec:
        if kind == "shared":
            mt, r = info[(0, c)]["match"], info[(0, c)]["r"]
            rows_fig.append((f"shared (r = {r:.2f}): {enc[0]} #{c} | {enc[1]} #{mt}", tiles_of(0, c), tiles_of(1, mt)))
        else:
            side = 0 if kind == "a" else 1
            t, r = tiles_of(side, c), info[(side, c)]["r"]
            rows_fig.append((f"only {enc[side]} #{c} (best r = {r:.2f})", t[:m], t[m : 2 * m]))
    if rows_fig:
        figure(rows_fig, a.tile_size, m).save(out / "figure.jpg", quality=92)
    print(f"wrote {out / 'index.html'}, concepts.csv and figure.jpg ({', '.join(fig_rows)})")


if __name__ == "__main__":
    main()
