"""Concept demo web app: click a tile on the slide and inspect the SAE concepts of its embedding.

    DEMO_DATA=/path/to/demo_data demo/.venv/bin/python demo/app.py      # or: demo/app.py /path/to/demo_data
    # then open http://127.0.0.1:7860 (GRADIO_SERVER_PORT=... for another port)

The data folder is not part of the repository: build it on TACC and copy it over (demo/README.md).
It holds what demo/prepare.py wrote, and optionally the slide file and the files below.
Everything runs locally; use public slides only (e.g. TCGA). The page separates what the SAE computes
(tile-level activations: exact) from our additions (sub-tile maps: estimates and attributions, each
shown with its check). See demo/FIDELITY.md for how each element relates to the PICASSO paper.

Optional parts:
  * gradient attribution inside the selected tile: needs torch + timm and access to paige-ai/Virchow2
    (demo/concept_attribution.py); DEMO_STAIN=0 turns it off;
  * sub-tile maps: shifted_codes.npz (and shifted_emb.npy) from demo/embed_shifted.py in the data folder;
  * test-set colour scale: concept_ref.npz from demo/concept_reference.py;
  * Emb2Img concept series: DEMO_PRIVATE=1 and steer/{raise_<c>.jpg, summary.json} from
    scripts/concept_steer.py. An Emb2Img model trained on controlled-access tiles makes private outputs;
  * concept descriptions and the concept to open on: descriptions.json (see demo/README.md);
  * expert review: DEMO_REVIEW=1 opens the review panel with descriptions hidden; review_list.json
    (demo/make_review_list.py) sets the concepts to rate; ratings go to DEMO_REVIEW_DIR (default:
    <data folder>/reviews). Guidelines and storage: demo/review.py.
"""
import json, os, pathlib, re, sys, threading

import gradio as gr

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from concept_core import ConceptDemo, colorbar  # noqa: E402
import review as rv  # noqa: E402

_data = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("DEMO_DATA")
if not _data:
    sys.exit("Set DEMO_DATA=/path/to/demo_data (or pass the folder): the demo's data is kept outside the repository, "
             "see demo/README.md")
CACHE = pathlib.Path(_data).expanduser()
if not (CACHE / "meta.json").exists():
    sys.exit(f"{CACHE} has no meta.json: point DEMO_DATA at a folder written by demo/prepare.py")
D = ConceptDemo(CACHE)
MAX_SHARE = 100          # filter slider: leave out concepts active on more than this % of the slide's tiles (100 = off)
ZOOM_R, ZOOM_PX = 7, 48  # close-up: 15 x 15 tiles around the selection (about 1.9 mm), 48 px per tile
UM_PER_TILE = 128        # 256 px at 0.5 um/px
FRAC = D.fine["frac"] if D.fine else 4
HAS_EMB = D.fine is not None and D.fine["emb"] is not None
PRIVATE = os.environ.get("DEMO_PRIVATE", "0") == "1"
STEER = CACHE / "steer"
STEER_SUMMARY = json.loads((STEER / "summary.json").read_text()) if (STEER / "summary.json").exists() else None
SAE_NAME = pathlib.Path(D.meta["sae"]).parent.name
REVIEW = os.environ.get("DEMO_REVIEW", "0") == "1"
RS = rv.ReviewStore(CACHE, os.environ.get("DEMO_REVIEW_DIR"), SAE_NAME, D.meta["slide_id"])
RS.concepts = [c for c in RS.concepts if D.frequency(c) > 0]      # only concepts active on this slide
START_FOCUS = D.start_concept       # descriptions.json "start_concept", when it is active on this slide
if REVIEW and RS.concepts:
    START_FOCUS = RS.concepts[0]
# otherwise the tile nearest the middle of the tissue
START = D.best_tile(START_FOCUS) if START_FOCUS is not None else \
    int(((D.coords - D.coords.mean(0)) ** 2).sum(1).argmin())

# Optional gradient attribution inside the selected tile: torch + timm (Virchow2 loads in the background).
try:
    if os.environ.get("DEMO_STAIN", "1") == "0":
        raise ImportError("DEMO_STAIN=0")
    import concept_attribution as ca
except ImportError as e:
    ca, STAIN_OFF = None, str(e)
_attr, _attr_lock = None, threading.Lock()
STAIN_METHODS = {"gradient × activation, block −6 (about 1 s)": "token",
                 "integrated gradients from a blurred tile (about 15 s on a Mac)": "ig"}
FINE_METHODS = {"deconvolved (Richardson–Lucy)": "deconvolved", "average of covering tiles": "average"}
FINE_VALUES = {"SAE activations (0 when not in the tile's top k)": "codes",
               "encoder score before top-k, clipped at 0": "scores"}
SCALE_MODES = {"held-out test tiles (fixed per concept)": "auto", "this slide only": "slide"}


def attributor():
    global _attr
    with _attr_lock:
        if _attr is None:
            print("loading Virchow2 for the attribution maps...", flush=True)
            _attr = ca.Attributor(ca.load_sae(CACHE / "sae_weights.npz"))
            print(f"Virchow2 ready on {_attr.device}", flush=True)
    return _attr


if ca is not None:
    threading.Thread(target=attributor, daemon=True).start()


# --- text ---------------------------------------------------------------------------------------
def pct(v):
    if v is None:
        return "n/a"
    return f"{100 * v:.2f}%" if v >= 0.0001 or v == 0 else f"{100 * v:.4f}%"


TRAINED_ON = f"; trained on {D.desc['sae_training']}" if D.desc.get("sae_training") else ""
REF_TEXT = (f"{D.ref['n_tiles']:,} random held-out test tiles" if D.ref else "no test-set reference loaded")
HEADER = (
    "## SAE concepts of one whole-slide image\n"
    f"Each tissue tile (256 × 256 px at 0.5 µm/px = {UM_PER_TILE} µm; resized to 224 px for the encoder) is one "
    f"**Virchow2 class-token embedding** (1,280-d, from TRIDENT). The **top-k sparse autoencoder** `{SAE_NAME}` "
    f"(PICASSO recipe; {D.meta['d_sae']:,} concepts, k = {D.k}{TRAINED_ON}) rewrites it as its "
    f"**{D.k} highest-scoring concepts**. Click a tile on the slide or in the close-up.\n\n"
    f"Slide: `{D.meta['slide_id']}` ({len(D.coords):,} tiles). Whether this slide was in the SAE's "
    f"training split has not been checked: treat it as possibly seen in training.")
EXACT_NOTE = (
    "**Exact (SAE output).** Each painted square is one tile; its opacity is the concept's activation on that tile "
    "divided by the scale below. Unpainted tissue: the concept is not among the tile's top "
    f"{D.k} scores, so its activation is 0 (that is how a top-k SAE works, not a display threshold).")
FINE_NOTE = (
    f"**Estimate (our addition).** The slide was re-embedded on {FRAC ** 2} grids of full tiles shifted by "
    f"1/{FRAC} tile; each {UM_PER_TILE // FRAC} µm cell gets a value from the {FRAC ** 2} tiles that cover it. "
    "*Average*: the mean of those tiles (no further assumption; spreads a concept over about one tile). "
    "*Deconvolved*: non-negative cell values whose means reproduce every tile's value; this assumes a tile's "
    "value is the mean of its cells, which a ViT with a top-k SAE does not guarantee. The check predicts a "
    "left-out grid (shifted by half a tile) from the other grids; compare it with the tile grid alone. "
    f"Cells below {int(100 * D.FINE_DRAW_MIN)}% of the colour scale are not drawn.")
STAIN_NOTE = (
    "**Attribution (our addition).** For one tile: how each of its 16 × 16 input patches (14 px of the 224 px input, "
    "about 8 µm) moves the concept's encoder score, traced through Virchow2 by gradient × activation at the patch "
    "tokens entering the 6th block from the end (or integrated gradients). Teal raises the score; magenta (signed) "
    "lowers it; one flat square per patch, scaled to the 99th percentile of |value| on this tile. It explains the "
    "score; it is not a segmentation. The button runs a masking test on the current tile: blur the top-10% "
    "patches and compare the score drop with blurring random 10% sets.")
ABOUT = f"""
| Panel | What it shows | Status |
|---|---|---|
| Concept table, gallery, close-up, whole slide | The SAE's top-{D.k} activations of each tile's TRIDENT Virchow2 class token | Exact: the computation used in training (encoder score, top-k, no clamping) |
| Colour scale | Activation ÷ the 99th percentile of the concept's activation where active, on {REF_TEXT} (`concept_ref.npz`) | Fixed per concept, so slides are comparable; the "this slide" scale makes a concept that is weak here look strong |
| Inside the tile, {FRAC} × {FRAC} | Shifted-grid estimate, average or deconvolved | Estimate; held-out-grid check shown per concept |
| Attribution, 16 × 16 | Gradient × activation, or integrated gradients, through Virchow2 | Explains the score; masking test per tile on request |
| Descriptions | Visual impressions of top tiles by non-pathologists (Claude) | **Unvalidated**: no annotation, pathologist review or automatic naming yet |
| Emb2Img series (private) | Images generated from a class token with the concept added at increasing strength | PICASSO's way to show a concept; private when the Emb2Img model was trained on controlled-access tiles |

**Limits.** The SAE sees one embedding per {UM_PER_TILE} µm tile, so anything finer is inferred. Concept IDs belong to this
SAE: another seed or setting gives other concepts, and only some of them have a close match. How each element relates to
the PICASSO paper is in `demo/FIDELITY.md`; claims about the paper stay marked "not verified" until checked against it.
"""


def concept_id(choice):
    return int(re.search(r"#(\d+)", choice).group(1))


def choice_label(c, i, desc):
    return f"{D.label(c, desc)}  ·  activation {D.activation(c)[i]:.2f}"


def ordered_concepts(i, max_share):
    """The tile's active concepts, strongest first, without those active on more than max_share % of the
    slide's tiles (100 = keep all). If the filter would leave none, all are kept (see filter_note)."""
    if max_share >= 100:
        return D.top_concepts(i, D.k)
    return D.top_concepts(i, D.k, max_freq=max_share / 100) or D.top_concepts(i, D.k)


def filter_note(i, max_share):
    if max_share >= 100:
        return ""
    kept = len(D.top_concepts(i, D.k, max_freq=max_share / 100))
    if kept == 0:
        return (f" **Filter:** every one of its {D.k} concepts is active on more than {max_share:.0f}% of the slide's "
                "tiles, so all are shown.")
    return (f" **Filter:** {D.k - kept} of its {D.k} concepts are left out (active on more than {max_share:.0f}% of the "
            f"slide's tiles); {kept} shown.")


def tile_table(i, hide, desc, mode):
    rows = []
    for r, (c, v) in enumerate(ordered_concepts(i, hide), 1):
        norm, _ = D.scale(c, mode)
        dsc = D.description(c) if desc else None
        rows.append([r, f"#{c}", round(v, 2), round(v / norm, 2), pct(D.test_frequency(c)),
                     pct(D.frequency(c)), f"{dsc[0]} [unvalidated]" if dsc else ""])
    return rows


# Described concepts (unvalidated visual impressions): a jump list for those active on this slide, and a table.
NAMED_HERE = sorted((c for c in D.named() if D.frequency(c) > 0), key=lambda c: -D.frequency(c))
NAMED_CHOICES = [f"#{c} — {D.named()[c]} [unvalidated]  ·  active on {pct(D.frequency(c))} of this slide" for c in NAMED_HERE]
NAMED_TABLE = (
    "Descriptions are visual impressions from each concept's top-activating tiles, written by a non-pathologist "
    "(Claude), **not validated** (no annotations, pathologist review or automatic naming yet). The other "
    f"{D.meta['d_sae'] - len(D.named()):,} concepts have no description.\n\n"
    "| Concept | Description | Described from | Active on this slide | Active on test tiles |\n|---|---|---|---|---|\n"
    + "".join(f"| #{c} | {n} | {D.description(c)[1]} | {pct(D.frequency(c))} | {pct(D.test_frequency(c))} |\n"
              for c, n in D.named().items()))


# --- views --------------------------------------------------------------------------------------
def attribution_grid(m, x, c, method):
    return m.token_map(x, c) if method == "token" else m.to_grid(m.ig_map(x, c))


def stain_view(c, i, method, signed):
    if ca is None:
        return None
    m = attributor()
    x = m.prepare(D.tile_image(i, 256))
    return ca.stain_overlay(D.tile_image(i, 320), attribution_grid(m, x, c, method), px=320,
                            tissue=ca.tissue_mask(x), signed=signed)


def heldout_text(c, values):
    h = D.heldout_check(c, values)
    if h["n_on"] == 0:
        return f"Held-out check: #{c} is not active on any tile of the left-out grid, so there is nothing to predict."
    return (f"**Held-out check, #{c}** ({h['n_windows']:,} tiles of the grid shifted half a tile in x and y, "
            f"{h['n_on']:,} with the concept active). Pearson r, predicted vs actual tile value: "
            f"tile grid alone (what the exact map knows) **{h['tile_grid']['r']:.3f}**; average of the other "
            f"{FRAC ** 2 - 1} grids **{h['average']['r']:.3f}**; deconvolved **{h['deconvolved']['r']:.3f}**. "
            f"Mean absolute error {h['tile_grid']['mae']:.3f} / {h['average']['mae']:.3f} / {h['deconvolved']['mae']:.3f}.")


REMOVE_LABELS = {"cls": "from the class token (no edit)", "sae_recon": "SAE reconstruction (control)",
                 "recon_without": "reconstruction with the concept set to 0 (PICASSO's removal)",
                 "cls_minus": "class token minus the concept's part"}


def steer_view(c):
    """(raise grid, raise text, remove grid, remove text) for concept c from the precomputed run."""
    if not PRIVATE:
        return None, "", None, ""
    from PIL import Image
    nan = float("nan")
    s = (STEER_SUMMARY or {}).get("concepts", {}).get(str(c))
    missing = (f"No precomputed Emb2Img series for #{c}. On TACC: `CONCEPTS={c} bash slurm/submit.sh concept-steer "
               f"<slide> <features.h5>`, then copy `raise_{c}.jpg`, `remove_{c}.jpg` and `summary.json` into `{STEER}`.")
    if not s:
        return None, missing, None, ""
    ref_src = s.get("ref_source", "99th percentile where active in the run's tile pool")
    banner = "**Private: generated by an Emb2Img model trained on controlled-access tiles.** "
    raise_img = raise_md = remove_img = remove_md = None
    if "raise" in s and (STEER / f"raise_{c}.jpg").exists():
        r = s["raise"]
        rows = "".join(f"| +{k} | {v.get('cond_concept_pre', nan):.2f} | {v.get('concept_pre', nan):.2f} | "
                       f"{100 * v.get('concept_on', nan):.0f}% | {v.get('cos_to_tile_cls', nan):.3f} |\n"
                       for k, v in r["mean"].items())
        raise_img = Image.open(STEER / f"raise_{c}.jpg").convert("RGB")
        raise_md = (
            f"#### Raise #{c}\n" + banner + f"Rows: {len(r['tiles'])} tiles of this slide where #{c} is not active; first "
            f"column the real tile, then images generated from its class token plus *s* × {s['ref_activation']:.2f} "
            f"({ref_src}) × the concept's decoder direction, all from the same noise. Means over those tiles:\n\n"
            "| strength *s* | concept score requested | score of the generated image (re-encoded) | concept active in "
            "the generated image | cosine to the tile's class token |\n|---|---|---|---|---|\n" + rows)
    if "remove" in s and (STEER / f"remove_{c}.jpg").exists():
        m = s["remove"]
        acts = m.get("activation_on_tiles", [])
        rows = "".join(f"| {REMOVE_LABELS.get(k, k)} | {v.get('cond_concept_pre', nan):.2f} | {v.get('concept_pre', nan):.2f} | "
                       f"{100 * v.get('concept_on', nan):.0f}% | {v.get('cos_to_tile_cls', nan):.3f} |\n"
                       for k, v in m["mean"].items())
        rec, wo = m["mean"].get("sae_recon", {}), m["mean"].get("recon_without", {})
        drop = 100 * (rec.get("concept_on", nan) - wo.get("concept_on", nan))
        remove_img = Image.open(STEER / f"remove_{c}.jpg").convert("RGB")
        remove_md = (
            f"#### Remove #{c}\n" + banner + f"Rows: the {len(m['tiles'])} tiles of this slide where #{c} is most active "
            + (f"(activation {min(acts):.2f}–{max(acts):.2f})" if acts else "") + "; first column the real tile, then "
            "images generated, from the same noise, from: the class token, the SAE reconstruction, the reconstruction "
            "with the concept set to 0, and the class token minus the concept's part. Compare the removal with the "
            "reconstruction (the control), not with the original: Emb2Img does not reproduce a tile exactly. "
            "Means over those tiles:\n\n| generated from | concept score requested | score of the generated image "
            "(re-encoded) | concept active in the generated image | cosine to the tile's class token |\n"
            "|---|---|---|---|---|\n" + rows
            + f"\nRemoval vs control: the share of generated images with #{c} active changes by **{-drop:+.0f} points** "
              f"(gate G8 asks for a drop of at least 50).")
    if raise_img is None and remove_img is None:
        return None, missing, None, ""
    return raise_img, raise_md or f"No raise series for #{c} in this run.", remove_img, remove_md or f"No removal series for #{c} in this run."


def concept_view(choice, i, desc, scale_label, stain_label, signed, fine_label, values_label, zoom_fine):
    if not choice:
        return ("", None, None, None, None, None, "", None, "", None, "", None, "")
    c = concept_id(choice)
    mode = SCALE_MODES[scale_label]
    _, scale_text = D.scale(c, mode)
    act, pre, kth = D.activation(c)[i], D.pre_score(i, c), D.kth_value(i)
    dsc = D.description(c) if desc else None
    gallery = [(D.tile_image(t, 192), f"{D.activation(c)[t]:.2f}")
               for t in D.concept_top_tiles(c, 8, exclude=i)]
    status = (f"active, activation **{act:.2f}** (its encoder score)" if act > 0 else
              f"**not active**: its encoder score {pre:.2f} is below the tile's lowest active score (rank {D.k}: {kth:.2f})")
    info = (f"### #{c}" + (f" — {dsc[0]}" if dsc else "") + "\n"
            + (f"*Description: unvalidated visual impression by a non-pathologist, from the {dsc[1]}.*\n\n" if dsc else "")
            + f"On the selected tile: {status}. Active on **{pct(D.frequency(c))}** of this slide's tiles"
            + (f" and on **{pct(D.test_frequency(c))}** of the {REF_TEXT}" if D.ref else "")
            + f". Colour scale: {scale_text}.")
    bar = colorbar(460, f"opacity = {scale_text.split(' (')[0]} (values above 1 drawn as 1)",
                   off_note="unpainted = not in the tile's top k")
    fine = None
    if D.fine is not None:
        fine = (FINE_METHODS[fine_label], FINE_VALUES[values_label] if HAS_EMB else "codes")
    heat = D.heatmap(c, mark=i, scale=mode)
    zoom = D.zoom_heatmap(c, i, ZOOM_R, ZOOM_PX, scale=mode, fine=fine if zoom_fine else None)
    inside = D.tile_inside(c, i, method=fine[0], values=fine[1], scale=mode) if fine else None
    stain = stain_view(c, i, STAIN_METHODS[stain_label], signed)
    steer_img, steer_md, steer_rm_img, steer_rm_md = steer_view(c)
    return (info, gallery, heat, zoom, bar, stain, "", inside, heldout_text(c, fine[1]) if fine else "",
            steer_img, steer_md, steer_rm_img, steer_rm_md)


def show_tile(i, hide, desc, scale_label, stain_label, signed, fine_label, values_label, zoom_fine, focus=None):
    choices = [choice_label(c, i, desc) for c, _ in ordered_concepts(i, hide)]
    value = choices[0]
    if focus is not None:
        value = next((ch for ch in choices if concept_id(ch) == focus), choice_label(focus, i, desc))
        if value not in choices:
            choices.append(value)
    x, y = D.coords[i]
    caption = (f"Tile {i:,} at level-0 ({x:,}, {y:,}), {UM_PER_TILE} µm square. Its {D.k} active concepts rebuild "
               f"its embedding with cosine similarity **{D.rebuild_cosine(i):.3f}**. Its lowest active encoder "
               f"score (rank {D.k}), the cut-off for 'active': {D.kth_value(i):.2f}." + filter_note(i, hide))
    view = concept_view(value, i, desc, scale_label, stain_label, signed, fine_label, values_label, zoom_fine)
    return (D.slide_marked(i), D.tile_image(i, 320), caption, tile_table(i, hide, desc, SCALE_MODES[scale_label]),
            gr.update(choices=choices, value=value), *view, i)


def run_masking_test(choice, i, stain_label):
    if ca is None or not choice:
        return "The attribution maps need torch + timm (see demo/README.md)."
    c = concept_id(choice)
    m = attributor()
    x = m.prepare(D.tile_image(i, 256))
    t = m.masking_test(x, c, attribution_grid(m, x, c, STAIN_METHODS[stain_label]))
    verdict = ("passes" if t["top"] > t["random_max"] else
               "partly passes (above the random mean, not above every random set)" if t["top"] > t["random"] else "fails")
    return (f"**Masking test, tile {i:,}, #{c}** (encoder score {t['score']:.2f} on the 224 px input). Blurring the "
            f"{t['n_patches']} highest-attribution patches lowers the score by **{100 * t['top']:.0f}%**; "
            f"{t['n_random']} random sets of {t['n_patches']}: {100 * t['random']:.0f}% ± {100 * t['random_sd']:.0f}% "
            f"(largest {100 * t['random_max']:.0f}%); the {t['n_patches']} lowest-attribution patches: "
            f"{100 * t['bottom']:.0f}%. The map **{verdict}** on this tile.")


# --- expert review (demo/review.py) -------------------------------------------------------------
def review_choices(reviewer):
    done = RS.answers(reviewer or "")
    n = len(RS.concepts)
    return [(f"{k + 1}/{n} · #{c}" + ("  ✓ rated" if c in done else ""), str(c)) for k, c in enumerate(RS.concepts)]


def review_progress(reviewer):
    if not RS.concepts:
        return "No review list in this data folder: rate whichever concept is shown (pick one in the dropdown above)."
    done = RS.answers(reviewer or "")
    k = sum(c in done for c in RS.concepts)
    return f"**{k} of {len(RS.concepts)}** concepts on the review list rated" + ("" if reviewer else " (enter your name to save and to see your progress)")


def reveal_text(c):
    d = D.description(c)
    return (f"**Our description of #{c}** (shown only after your rating; unvalidated, by a non-pathologist, "
            f"from the {d[1]}): *{d[0]}*" if d else f"We have no description of #{c}.")


def form_values(choice, reviewer):
    """The rating form for the concept in the main dropdown, filled with this reviewer's saved answer."""
    if not choice:
        return ("Pick a concept first.", None, "", None, [], None, None, 3, "", "")
    c = concept_id(choice)
    a = RS.answers(reviewer or "").get(c)
    head = f"### Your rating of #{c}" + ("  (saved earlier: change and save again to update)" if a else "")
    if not a:
        return (head, None, "", None, [], None, None if PRIVATE else "Not shown", 3, "", "")
    useful = [u for u in a.get("useful_for", "").split("; ") if u in rv.USEFUL]
    return (head, a.get("coherent") or None, a.get("shows", ""), a.get("category") or None, useful,
            a.get("slide_map") or None, a.get("emb2img_raise") or None, int(a.get("confidence") or 3),
            a.get("comment", ""), reveal_text(c))


def save_rating(reviewer, choice, coherent, shows, category, useful, slide_map, emb, conf, comment, desc_shown):
    keep = (gr.update(), gr.update(), gr.update(), gr.update())
    if not (reviewer or "").strip():
        return ("Enter your name at the top of the review panel first.", *keep)
    if not choice or not coherent or not category:
        return ("Please answer at least *One coherent feature?* and *Category*.", *keep)
    c = concept_id(choice)
    path = RS.save(reviewer, c, coherent=coherent, shows=(shows or "").strip(), category=category,
                   useful_for="; ".join(useful or []), slide_map=slide_map or "", emb2img_raise=emb or "",
                   confidence=int(conf), comment=(comment or "").strip(), descriptions_hidden=not desc_shown)
    return (f"Saved your rating of #{c} to `{path}`.", gr.update(value=str(path), visible=True), reveal_text(c),
            gr.update(choices=review_choices(reviewer)), review_progress(reviewer))


# --- page ---------------------------------------------------------------------------------------
with gr.Blocks(title="SAE concept demo") as app:
    gr.Markdown(HEADER)
    state = gr.State(START)
    with gr.Accordion("Expert review: guidelines, your name and the concepts to rate", open=REVIEW):
        with gr.Accordion("Guidelines for reviewers (please read first)", open=REVIEW):
            gr.Markdown(rv.GUIDELINES.replace("{ref}", REF_TEXT if D.ref else "this slide only"))
        with gr.Row():
            reviewer = gr.Textbox(label="Your name (ratings are saved under it)", scale=2)
            review_pick = gr.Dropdown(label="Concept on the review list", choices=review_choices(""),
                                      value=str(RS.concepts[0]) if RS.concepts else None, scale=3,
                                      visible=bool(RS.concepts))
            prev_btn = gr.Button("◀ Previous", visible=bool(RS.concepts), scale=1)
            next_btn = gr.Button("Next ▶", visible=bool(RS.concepts), scale=1)
        progress = gr.Markdown(review_progress(""))
    with gr.Row():
        desc = gr.Checkbox(value=not REVIEW, label="Show unvalidated descriptions next to concept IDs")
        hide = gr.Slider(1, 100, value=MAX_SHARE, step=1,
                         label="Leave out concepts active on more than this % of the slide's tiles (100 = keep all)")
        scale = gr.Radio(list(SCALE_MODES), value=list(SCALE_MODES)[0 if D.ref else 1],
                         label="Colour scale: activation ÷ its 99th percentile where active, on")
    with gr.Row():
        slide = gr.Image(label="Whole slide: click on tissue", type="pil", interactive=False, height=430)
        with gr.Column():
            tile = gr.Image(label="Selected tile", type="pil", interactive=False, height=320)
            caption = gr.Markdown()
    with gr.Row():
        table = gr.Dataframe(headers=["rank", "concept", "activation", "÷ scale", "test tiles active",
                                      "this slide active", "description"],
                             label=f"The tile's {D.k} active concepts (SAE output)", wrap=True, max_height=330)
        with gr.Column():
            pick = gr.Dropdown(label="Show a concept (the tile's active concepts, strongest first)", choices=[])
            named = gr.Dropdown(label="Or jump to a described concept (goes to the tile where it is most active)",
                                choices=NAMED_CHOICES, value=None, visible=bool(NAMED_CHOICES) and not REVIEW)
            with gr.Accordion(f"Described concepts ({len(D.named())}) and where the descriptions come from",
                              open=False, visible=bool(D.named()) and not REVIEW):
                gr.Markdown(NAMED_TABLE)
    info = gr.Markdown()
    gallery = gr.Gallery(label="Tiles of this slide where the concept is most active (caption: activation)",
                         columns=8, height=200)
    gr.Markdown(EXACT_NOTE)
    with gr.Row():
        zoom = gr.Image(label="Close-up: 15 × 15 tiles around your tile (gold); click to select", type="pil",
                        interactive=False, height=480)
        heat = gr.Image(label="Whole slide", type="pil", interactive=False, height=480)
    bar = gr.Image(type="pil", interactive=False, height=90, show_label=False)

    with gr.Accordion("Rate this concept (expert review)", open=REVIEW):
        form_head = gr.Markdown()
        with gr.Row():
            r_coherent = gr.Radio(rv.COHERENT, label="1. Do the strongest tiles share one coherent feature?")
            r_category = gr.Radio(rv.CATEGORY, label="3. Category (best fit)")
        r_shows = gr.Textbox(label="2. What does it show? (your term; leave empty if you cannot name it)")
        with gr.Row():
            r_useful = gr.CheckboxGroup(rv.USEFUL, label="4. Useful for (tick all that apply)")
            r_map = gr.Radio(rv.FOLLOWS, label="5. Does the whole-slide map follow that feature?")
            r_emb = gr.Radio(rv.EMB2IMG, value=None if PRIVATE else "Not shown",
                             label="6. Generated images: does raising the concept add the feature?")
        with gr.Row():
            r_conf = gr.Slider(1, 5, value=3, step=1, label="Confidence (1 = guess, 5 = certain)")
            r_comment = gr.Textbox(label="Comments (optional)", lines=2, scale=2)
        save_btn = gr.Button("Save rating", variant="primary")
        save_md = gr.Markdown()
        reveal = gr.Markdown()
        ratings_file = gr.File(label="Your ratings (CSV): download and send back", visible=False)

    with gr.Accordion("Inside the tile: our additions, not the SAE's output", open=True,
                      visible=ca is not None or D.fine is not None):
        with gr.Row():
            with gr.Column(visible=ca is not None):
                stain = gr.Image(label="Attribution, 16 × 16 patches (about 8 µm)", type="pil", interactive=False,
                                 height=360)
                stain_method = gr.Radio(list(STAIN_METHODS), value=list(STAIN_METHODS)[0], label="Method")
                signed = gr.Checkbox(value=True, label="Signed (magenta = lowers the score)")
                test_btn = gr.Button("Run the masking test on this tile")
                test_md = gr.Markdown()
                gr.Markdown(STAIN_NOTE)
            with gr.Column(visible=D.fine is not None):
                inside = gr.Image(label=f"Shifted-grid estimate, {FRAC} × {FRAC} cells (about {UM_PER_TILE // FRAC} µm)",
                                  type="pil", interactive=False, height=360)
                fine_method = gr.Radio(list(FINE_METHODS), value=list(FINE_METHODS)[0], label="Estimate")
                fine_values = gr.Radio(list(FINE_VALUES) if HAS_EMB else list(FINE_VALUES)[:1],
                                       value=list(FINE_VALUES)[0],
                                       label="Tile values" + ("" if HAS_EMB else
                                                              " (pre-top-k scores need shifted_emb.npy from TACC)"))
                zoom_fine = gr.Checkbox(value=False, label="Draw this estimate in the close-up instead of the exact tiles")
                heldout = gr.Markdown()
                gr.Markdown(FINE_NOTE)

    with gr.Accordion("Emb2Img concept series (PRIVATE: model trained on controlled-access tiles)",
                      open=True, visible=PRIVATE):
        with gr.Row():
            with gr.Column():
                steer_img = gr.Image(type="pil", interactive=False, label="Raise: real tile, then s = 0, 0.5, 1, 2, 4")
                steer_md = gr.Markdown()
            with gr.Column():
                steer_rm_img = gr.Image(type="pil", interactive=False,
                                        label="Remove: real tile, then class token, reconstruction, concept = 0, class token − concept")
                steer_rm_md = gr.Markdown()
    with gr.Accordion("About: what is exact and what is estimated", open=False):
        gr.Markdown(ABOUT)

    opts = [hide, desc, scale, stain_method, signed, fine_method, fine_values, zoom_fine]
    view_in = [pick, state, desc, scale, stain_method, signed, fine_method, fine_values, zoom_fine]
    view_outs = [info, gallery, heat, zoom, bar, stain, test_md, inside, heldout, steer_img, steer_md, steer_rm_img, steer_rm_md]
    outs = [slide, tile, caption, table, pick, *view_outs, state]

    # Gradio passes the click (SelectData) only to a parameter annotated with it, not through *args.
    def on_click(i, hide_, desc_, scale_, stain_, signed_, fine_, values_, zfine_, evt: gr.SelectData):
        j = D.tile_from_thumb(*evt.index)
        if j is None:
            gr.Info("That spot has no tissue tile: click on the tissue.")
            j = i
        return show_tile(j, hide_, desc_, scale_, stain_, signed_, fine_, values_, zfine_)

    def on_zoom_click(i, hide_, desc_, scale_, stain_, signed_, fine_, values_, zfine_, evt: gr.SelectData):
        j = D.tile_from_zoom(i, *evt.index, ZOOM_R, ZOOM_PX)
        if j is None:
            gr.Info("That spot has no tissue tile: click on the tissue.")
            j = i
        return show_tile(j, hide_, desc_, scale_, stain_, signed_, fine_, values_, zfine_)

    app.load(lambda *o: show_tile(START, *o, focus=START_FOCUS), inputs=opts, outputs=outs)
    slide.select(on_click, inputs=[state, *opts], outputs=outs)
    zoom.select(on_zoom_click, inputs=[state, *opts], outputs=outs)
    desc.change(show_tile, inputs=[state, *opts], outputs=outs)
    # dragging or typing a value; while one update runs, only the latest value is queued
    hide.change(show_tile, inputs=[state, *opts], outputs=outs, trigger_mode="always_last")
    for o in (pick, scale, stain_method, signed, fine_method, fine_values, zoom_fine):
        o.change(concept_view, inputs=view_in, outputs=view_outs)
    def on_named(choice, *o):
        if not choice:
            return (gr.update(),) * len(outs)
        c = concept_id(choice)
        return show_tile(D.best_tile(c), *o, focus=c)

    named.input(on_named, inputs=[named, *opts], outputs=outs)

    form = [form_head, r_coherent, r_shows, r_category, r_useful, r_map, r_emb, r_conf, r_comment, reveal]

    def go_review(c, reviewer_, *o):
        tile_out = show_tile(D.best_tile(c), *o, focus=c)
        return (*tile_out, *form_values(tile_out[4]["value"], reviewer_), gr.update(value=str(c)), "")

    def on_review_pick(value, reviewer_, *o):
        if not value:
            return (gr.update(),) * (len(outs) + len(form) + 2)
        return go_review(int(value), reviewer_, *o)

    def step(delta):
        def f(value, reviewer_, *o):
            k = RS.concepts.index(int(value)) if value and int(value) in RS.concepts else -delta
            return go_review(RS.concepts[(k + delta) % len(RS.concepts)], reviewer_, *o)
        return f

    review_outs = [*outs, *form, review_pick, save_md]
    review_pick.input(on_review_pick, inputs=[review_pick, reviewer, *opts], outputs=review_outs)
    prev_btn.click(step(-1), inputs=[review_pick, reviewer, *opts], outputs=review_outs)
    next_btn.click(step(1), inputs=[review_pick, reviewer, *opts], outputs=review_outs)
    pick.change(form_values, inputs=[pick, reviewer], outputs=form)
    reviewer.blur(lambda r, ch: (gr.update(choices=review_choices(r)), review_progress(r), *form_values(ch, r)),
                  inputs=[reviewer, pick], outputs=[review_pick, progress, *form])
    save_btn.click(save_rating, inputs=[reviewer, pick, r_coherent, r_shows, r_category, r_useful, r_map, r_emb,
                                        r_conf, r_comment, desc],
                   outputs=[save_md, ratings_file, reveal, review_pick, progress])
    test_btn.click(run_masking_test, inputs=[pick, state, stain_method], outputs=test_md)

if __name__ == "__main__":
    app.launch(server_name="127.0.0.1", server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
               allowed_paths=[str(RS.dir)])       # lets the reviewer download their ratings CSV
