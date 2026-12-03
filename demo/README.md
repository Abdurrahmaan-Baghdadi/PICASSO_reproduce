# Concept demo

Click a tile of a whole-slide image and see which sparse-autoencoder concepts it activates, what
each concept looks like, and where it fires on the slide. Two front ends share one core:

| File | What it is |
|---|---|
| `app.py` | Web app (Gradio): click the slide, see the tile, its 30 active concepts with their numbers, each concept's top tiles, an exact tile-level close-up (clickable) and whole-slide map; optional sub-tile maps with their checks, and a private Emb2Img series |
| `concept_demo.ipynb` | The same steps as a notebook: slide, tile, embedding, live TopK encoding, rebuild, concept tiles, heatmap |
| `concept_core.py` | Shared code: NumPy SAE (encode/decode), tile lookup and images, concept activations and heatmaps |
| `prepare.py` | One-off: encodes every tile of one slide with a trained SAE and writes the files the demo reads |
| `embed_shifted.py` | Optional, GPU: re-embeds the slide on shifted tile grids for finer maps (4 x 4 cells per tile) |
| `concept_attribution.py` | Optional, torch: gradient attribution of a concept inside one tile (16 x 16 patches, signed), and its masking test |
| `concept_reference.py` | One-off, NumPy: each concept's 99th-percentile activation on held-out test tiles, the fixed colour scale |
| `review.py` | Expert review: the reviewer guidelines, the rating form's options and where ratings are saved (section 7) |
| `make_review_list.py` | One-off: chooses the concepts to rate and writes `review_list.json` (section 7) |
| `FIDELITY.md` | How each element of the demo relates to the PICASSO paper and what is ours |

The demo needs **no GPU and no torch**: `prepare.py` (run once, in the `picasso` env) exports the SAE
weights and every tile's top-k code to NumPy files. Only the optional stain map (section 5) uses torch.
Use only **public** slides (e.g. TCGA) for a demo you show; never controlled-access (CCDI) images.

**What is exact and what is estimated.** The concept table, gallery, close-up and whole-slide map show
the SAE's own output: the top-k activations of each tile's TRIDENT Virchow2 class token, computed as
in training. Everything inside a tile (sections 4 and 5) is our addition, not part of PICASSO's method:
an estimate or an attribution, shown in its own panel with its check. Descriptions of concepts are
unvalidated (see Notes). The page's **About** panel and `FIDELITY.md` give the details.

## The data folder (not in this repository)

The repository holds code only. Weights, codes, references, descriptions and images are built on TACC
(or wherever the SAE lives), copied over separately, and kept outside git. The demo reads one folder,
given as `DEMO_DATA=/path/to/demo_data` or as the app's argument:

| File | Needed | Written by |
|---|---|---|
| `meta.json`, `sae_weights.npz`, `codes.npz` | yes | `prepare.py` (section 2) |
| the slide file (`.svs`) | yes, at the path in `meta.json` or inside the folder | GDC download |
| `concept_ref.npz` | no: fixed colour scale | `concept_reference.py` (section 2) |
| `shifted_codes.npz`, `shifted_emb.npy`, `shifted_info.json` | no: sub-tile maps | `embed_shifted.py` (section 4) |
| `descriptions.json` | no: concept descriptions and the concept to open on | written by hand (below) |
| `steer/raise_<c>.jpg`, `steer/remove_<c>.jpg`, `steer/summary.json` | no: Emb2Img panel, with `DEMO_PRIVATE=1` | `scripts/concept_steer.py` (section 6) |
| `review_list.json` | no: the concepts an expert rates | `make_review_list.py` (section 7) |
| `reviews/<name>.csv` | written by the app: expert ratings | the review panel (section 7) |

`descriptions.json` (applies only to the SAE named in `sae`; `source` is a key of `sources`):

```json
{
  "sae": "<SAE run name, e.g. virchow2_cls_x32_k30_seed42>",
  "sae_training": "<what the SAE was trained on, shown in the page header>",
  "start_concept": 123,
  "sources": {"grids": "concept-job top-tile grids"},
  "concepts": {"123": {"text": "<what the top tiles show>", "source": "grids"}}
}
```

To move a folder built on TACC: `tar czf demo_data.tgz -C <parent> <folder>` there, then `scp` it to
the machine running the demo and unpack it anywhere outside the repository.

## 1. Inputs

- a trained SAE (`$OUTPUT_ROOT/sae/<run>/sae.pt`)
- the slide's TRIDENT features, `.../20x_256px_0px_overlap/features_virchow2/<slide>.h5`
- the slide file itself (`.svs`), e.g. downloaded from the GDC

## 2. Prepare (once)

```bash
conda activate picasso
python demo/prepare.py \
    --sae "$OUTPUT_ROOT/sae/<run>/sae.pt" \
    --features "<TRIDENT dir>/20x_256px_0px_overlap/features_virchow2/<slide>.h5" \
    --slide "<slides dir>/<slide>.svs" \
    --out <demo data folder>
```

Then the colour-scale reference, from the top-k codes of the held-out test tiles that the concept job
already wrote (`scripts/concept_tiles.py`, its `cache.npz`):

```bash
python demo/concept_reference.py --cache "$OUTPUT_ROOT/concepts/<table>/cache.npz" \
    --sae-name <run> --out <demo data folder>/concept_ref.npz
```

Without it the maps fall back to a scale from this slide alone (the page says which). That scale
divides by the slide's own 99th percentile, so a concept that is weak on this slide looks as strong as
anywhere.

## 3. Run

```bash
python3 -m venv demo/.venv
demo/.venv/bin/pip install -r demo/requirements.txt
DEMO_DATA=/path/to/demo_data demo/.venv/bin/python demo/app.py      # open http://127.0.0.1:7860
DEMO_DATA=/path/to/demo_data demo/.venv/bin/jupyter lab demo/concept_demo.ipynb
```

## 4. Finer maps inside a tile (optional, GPU)

The SAE sees one embedding per 256 px tile, so the exact maps stop at whole tiles.
`embed_shifted.py` embeds the slide again with the tile grid shifted by a quarter tile in x and y
(16 grids of ordinary full tiles) and writes the SAE codes (`shifted_codes.npz`) and, with
`--save-emb` (the default in the TACC job), every shifted tile's class token (`shifted_emb.npy`,
about 0.8 GB for a large slide). With these in the data folder the page adds a 4 x 4-cell estimate
inside the tile (cells of about 32 um). Each cell lies in 16 shifted tiles, so its value is estimated:

- **average**: the mean of the 16 tiles that cover it (no further assumption; spreads a concept over
  about one tile);
- **deconvolved**: non-negative cell values whose means best reproduce every tile's value
  (Richardson-Lucy, 60 iterations). This assumes a tile's value is the mean of its cells, which a ViT
  with a top-k SAE does not guarantee.

Tile values are either the SAE activations (0 where the concept is not in a tile's top k, so weak
presence is censored) or, with `shifted_emb.npy`, the encoder score before top-k clipped at 0.

**Held-out check** (shown per concept on the page): the grid shifted by half a tile is left out, the
cells are estimated from the other 15 grids, and the left-out tiles are predicted (each = mean of its
cells). The page reports Pearson r and mean absolute error for the tile grid alone, the average and
the deconvolution. It is still an estimate: it predicts other tile-sized windows, not what is inside a
32 um cell. Run it on TACC (needs Virchow2):

```bash
bash slurm/submit.sh demo-shifted <slide file> <TRIDENT features_virchow2/<slide>.h5>
```

then copy `shifted_codes.npz`, `shifted_emb.npy` and `shifted_info.json` from
`$OUTPUT_ROOT/demo_shifted/<slide>/` into the data folder. `shifted_info.json` checks the unshifted
grid against the TRIDENT features (cosine and top-k overlap).

## 5. Concept stain inside a tile (optional, torch)

With torch, torchvision and timm in the demo venv and access to `paige-ai/Virchow2` (gated: log in
with `hf auth login`; the weights, about 2.5 GB, download on first use), the app adds a **Concept
stain** panel: the selected tile with each of its 16 x 16 Virchow2 patches (about 8 um) coloured by how
much it pushes the chosen concept up. The concept's SAE score is linear in the class token, so the
score is traced back with gradient x activation on the patch tokens entering the sixth block from the
end (`concept_attribution.py`), or with integrated gradients from a blurred copy of the tile (summed
per patch). The map is drawn as one flat square per patch, signed by default (teal raises the score,
magenta lowers it), scaled to the 99th percentile of |value| on the tile. Virchow2 loads in the
background at startup (MPS on a Mac). `DEMO_STAIN=0` turns the panel off.

```bash
demo/.venv/bin/pip install torch torchvision timm
```

It is an explanation of the model, not a measurement. The page's **Run the masking test on this
tile** button checks it on the current tile and concept: blur the 10% of patches the map marks, 8
random sets of 10%, and the lowest 10%, and compare how much the concept's score drops.

## 6. Emb2Img series (optional, private)

PICASSO shows a concept by generating images from an embedding with the concept added at increasing
strength (Emb2Img). `scripts/concept_steer.py` does this on TACC; copy its `raise_<c>.jpg`,
`remove_<c>.jpg` and `summary.json` into the data folder's `steer/` and start the app with
`DEMO_PRIVATE=1`. The panel shows the grids and, per strength, the score requested, the score of the
generated image re-encoded by Virchow2, how often the concept is active in it, and its cosine to the
tile. An Emb2Img model trained on controlled-access tiles makes outputs that stay private (check the
data use agreement before showing them), even for a public slide.

```bash
CONCEPTS=<id>,<id> bash slurm/submit.sh concept-steer <slide file> <features.h5>   # on TACC
DEMO_PRIVATE=1 DEMO_DATA=/path/to/demo_data demo/.venv/bin/python demo/app.py
```

## 7. Expert review of concepts

For a pathologist to judge whether concepts are coherent and useful. `DEMO_REVIEW=1` opens the
review panel: guidelines (`review.py`, `GUIDELINES`), a name box, the list of concepts to rate with
Previous / Next, and a rating form under the maps. Our descriptions are hidden (the described-concept
list and table too) and shown only after a rating is saved, so they cannot anchor it. The questions:
one coherent feature (yes / partly / no), what it shows (free text), category, useful for (several),
whether the slide map follows the feature, whether raising the concept in Emb2Img adds it (private
mode only), confidence 1–5, and a comment.

Ratings are appended to `<DEMO_REVIEW_DIR>/<name>.csv` (default `<data folder>/reviews/`), one row per
save; the latest row per concept counts, and coming back with the same name restores the answers.
The page offers the CSV for download.

The concepts to rate come from `review_list.json` in the data folder:

```bash
demo/.venv/bin/python demo/make_review_list.py --data <demo data folder> \
    --concepts-csv "$OUTPUT_ROOT/concepts/<table>/concepts.csv"      # optional: the concept job's list
```

It keeps concepts active on at least 8 tiles of the slide (a reviewer needs examples), taking concepts
named with `--include`, then described ones, then the concept job's list, then other concepts of the
slide spread over its frequency range (`--n`, default 24), and shuffles them. Each entry records why it
was chosen; the panel does not show that. Without the file, the reviewer rates whatever concept is
selected.

```bash
DEMO_REVIEW=1 DEMO_DATA=/path/to/demo_data demo/.venv/bin/python demo/app.py
```

## Notes

- **Leave out concepts active on more than X% of this slide's tiles** (web app slider, 1–100; 100, the
  default, keeps all; `max_freq=X/100` in the notebook): a few concepts fire on most tiles of a slide
  and top almost every click. Lower values keep only rarer, more specific concepts in the tile's table
  and dropdown; the tile caption says how many were left out. If none would remain, all are shown.
  The maps and activations are unchanged: the filter only hides rows.
- Concept descriptions come only from the data folder's `descriptions.json`. They are visual
  impressions from each concept's top-activating tiles, not checked against any annotation or by a
  pathologist. The web app shows every concept by ID first; a description, where one exists, follows
  marked "[unvalidated]" with its source (a checkbox hides them). **Described concepts** lists them,
  and the jump list goes to the tile where the chosen one is most active.
- The NumPy encoder is checked against the torch codes in the notebook (step 4).
- **Close-up heatmap**: the 15 × 15 tiles (about 1.9 mm) around the selected tile at readable
  resolution, each tile tinted by the concept's activation. Concepts are per tile (one embedding per
  256 px tile), so this is the finest level the SAE sees; it does not show where inside a tile the
  concept is. Click a tile in the close-up to select it.
- Port: `GRADIO_SERVER_PORT=7861 DEMO_DATA=... demo/.venv/bin/python demo/app.py` runs a second copy.
