"""Expert review of SAE concepts in the demo: the guidelines shown to the reviewer, the rating form's
options, and where ratings are kept.

Ratings go to <review dir>/<reviewer>.csv (default review dir: <data folder>/reviews), one row per
save; the latest row for a concept is the current answer. The concepts to review come from the data
folder's review_list.json (demo/make_review_list.py); without it the reviewer rates whichever concept
is selected.
"""
from __future__ import annotations

import csv, datetime, json, pathlib, re

COHERENT = ["Yes: one clear feature", "Partly: one main feature, with exceptions", "No: mixed or unclear"]
CATEGORY = ["Tumour or diagnostic feature", "Normal tissue or structure", "Cell type",
            "Reactive or non-neoplastic change", "Artifact or technical (stain, blur, fold, pen, edge)",
            "Background or non-tissue", "Unclear"]
USEFUL = ["Diagnosis or grading", "Describing tissue composition", "Quality control (flagging artifacts)",
          "Not useful"]
FOLLOWS = ["Yes", "Partly", "No", "Not checked"]
EMB2IMG = ["Yes", "Partly", "No", "Not shown"]
FIELDS = ["time", "reviewer", "sae", "slide_id", "concept", "coherent", "shows", "category", "useful_for",
          "slide_map", "emb2img_raise", "confidence", "comment", "descriptions_hidden"]

GUIDELINES = """
#### Purpose
Each **concept** is one direction learned by a sparse autoencoder from Virchow2 embeddings of 128 µm
tissue tiles; the model was never told what to learn. Your rating tells us whether a concept
corresponds to something a pathologist recognises, and whether it would be useful. Our own descriptions
are hidden while you rate, so that they do not steer you. About 2–3 minutes per concept.

#### For each concept
1. **Strongest tiles.** Look at the tiles of this slide where the concept is most active (the row of
   tiles under the concept's heading). Do they share **one** visual feature? Judge the whole set, not
   one tile.
2. **Where it fires.** Look at the whole-slide map and the 15 × 15-tile close-up. Does the concept
   follow that feature across the slide (and stay off where the feature is absent)? Click other tiles
   to check.
3. **Generated images** (only if the Emb2Img panel is shown). In the *raise* row, a tile without the
   concept is regenerated with more and more of it added. Does the feature appear as it grows? These
   images are synthetic: judge the feature, not image quality.
4. **Fill in the form** and press **Save**. Then go to the next concept.

#### How to answer
- **One coherent feature?** *Yes* if nearly all strong tiles show it; *Partly* if most do; *No* if
  they look mixed or you cannot say what they share.
- **What does it show?** Your own term, as specific as the tiles allow (e.g. "microvascular
  proliferation", "perinuclear halos", "pen ink"). Leave it empty if you cannot name it.
- **Category.** The single best fit. Artifacts (stain differences, blur, folds, pen, tissue edges) are
  worth flagging: they are what a model should not rely on.
- **Useful for.** Tick every use you would see for it; *Not useful* if none.
- **Confidence.** 1 = guess, 5 = certain.

#### Things to keep in mind
- The model sees each **128 µm tile as a whole** (256 px at 0.5 µm/px). A concept says something is
  in the tile, not where inside it; finer maps are our estimates.
- Activations are exact model outputs; the colour scale is fixed per concept using {ref}, so a
  faint map means the concept is weak here, not that it is absent elsewhere.
- This is **one slide**. A rare concept may have few strong tiles here; say so in the comment.
- Concept numbers are arbitrary labels and mean nothing on their own.
- After you save, our (unvalidated, non-pathologist) description is shown for comparison. Your rating
  is recorded before you see it.

#### Returning your ratings
Ratings are saved as you go, in a CSV file named after you (shown after the first save, with a
download link). Send that file back. You can stop at any time and continue later with the same name.
"""


def safe_name(reviewer: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", reviewer.strip())[:60] or "reviewer"


class ReviewStore:
    def __init__(self, data_dir, review_dir=None, sae: str = "", slide_id: str = ""):
        d = pathlib.Path(data_dir)
        self.dir = pathlib.Path(review_dir) if review_dir else d / "reviews"
        self.sae, self.slide_id = sae, slide_id
        self.concepts: list[int] = []
        p = d / "review_list.json"
        if p.exists():
            j = json.loads(p.read_text())
            if not j.get("sae") or j["sae"] in sae:
                self.concepts = [int(c["id"]) if isinstance(c, dict) else int(c) for c in j["concepts"]]

    def path(self, reviewer: str) -> pathlib.Path:
        return self.dir / f"{safe_name(reviewer)}.csv"

    def answers(self, reviewer: str) -> dict[int, dict]:
        """Latest saved answer per concept for this reviewer."""
        p = self.path(reviewer)
        if not reviewer.strip() or not p.exists():
            return {}
        out = {}
        with p.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("slide_id", self.slide_id) == self.slide_id:
                    out[int(row["concept"])] = row
        return out

    def save(self, reviewer: str, concept: int, **answer) -> pathlib.Path:
        p = self.path(reviewer)
        p.parent.mkdir(parents=True, exist_ok=True)
        new = not p.exists()
        row = {"time": datetime.datetime.now().isoformat(timespec="seconds"), "reviewer": reviewer.strip(),
               "sae": self.sae, "slide_id": self.slide_id, "concept": concept, **answer}
        with p.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, "") for k in FIELDS})
        return p
