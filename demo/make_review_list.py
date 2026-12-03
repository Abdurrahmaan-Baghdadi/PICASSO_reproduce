"""Choose the concepts an expert rates in the demo's review panel and write <data folder>/review_list.json.

    demo/.venv/bin/python demo/make_review_list.py --data <demo data folder> \\
        [--concepts-csv <concept job>/concepts.csv] [--include 101,202] [--n 24]

Only concepts active on enough tiles of the demo slide can be judged there (--min-tiles). In order:
  1. --include: concepts you name;
  2. concepts with a description in descriptions.json;
  3. the concept job's listed concepts (concepts.csv from scripts/concept_tiles.py: shared with the
     other encoder, or found in this encoder only), for the data folder's SAE;
  4. up to --n, other concepts of the slide spread evenly over its frequency range, leaving out those
     broad on this slide (--max-slide-freq) or on the held-out test tiles (--max-test-freq).
The list is shuffled with --seed, so the order says nothing about how a concept was chosen; each
entry keeps its reason ("why") for the analysis, which the review panel does not show.
"""
import argparse, csv, json, pathlib, random, sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from concept_core import ConceptDemo  # noqa: E402

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--data", required=True, type=pathlib.Path, help="demo data folder")
p.add_argument("--concepts-csv", type=pathlib.Path, help="concepts.csv of the concept job (optional)")
p.add_argument("--include", default="", help="comma-separated concept ids to put on the list first")
p.add_argument("--n", type=int, default=24, help="list length")
p.add_argument("--min-tiles", type=int, default=8, help="tiles of the slide a concept must be active on")
p.add_argument("--max-slide-freq", type=float, default=0.3)
p.add_argument("--max-test-freq", type=float, default=0.2)
p.add_argument("--seed", type=int, default=0)
a = p.parse_args()

D = ConceptDemo(a.data)
sae = pathlib.Path(D.meta["sae"]).parent.name
n_tiles = len(D.coords)
judgeable = lambda c: D.frequency(c) * n_tiles >= a.min_tiles
chosen: dict[int, str] = {}


def add(c, why):
    if c not in chosen and judgeable(c) and len(chosen) < a.n:
        chosen[c] = why


for c in (int(x) for x in a.include.split(",") if x.strip()):
    add(c, "named by hand")
for c in D.named():
    add(c, "has a description")
if a.concepts_csv:
    with a.concepts_csv.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run"] == sae:
                add(int(row["concept"]), f"concept job: {row['kind']} (match r {float(row['r']):.2f})")


def eligible(c):
    tf = D.test_frequency(c)
    return judgeable(c) and D.freq[c] <= a.max_slide_freq and (tf is None or tf <= a.max_test_freq) and c not in chosen


rest = [int(c) for c in np.argsort(-D.freq) if D.freq[c] > 0 and eligible(int(c))]
k = a.n - len(chosen)
if k > 0 and rest:      # spread over the frequency range, not only the most frequent
    for j in np.unique(np.linspace(0, len(rest) - 1, min(k, len(rest))).round().astype(int)):
        add(rest[j], f"slide concept, active on {100 * D.freq[rest[j]]:.2f}% of its tiles")

items = [{"id": c, "why": why, "slide_freq": round(float(D.freq[c]), 5)} for c, why in chosen.items()]
random.Random(a.seed).shuffle(items)
out = {"sae": sae, "slide_id": D.meta["slide_id"], "concepts": items,
       "how_chosen": (f"demo/make_review_list.py: concepts active on at least {a.min_tiles} tiles of the slide; "
                      "by hand, then described, then the concept job's list, then other slide concepts spread over "
                      f"the frequency range with slide frequency <= {a.max_slide_freq} and test frequency <= {a.max_test_freq}; "
                      f"shuffled (seed {a.seed}).")}
(a.data / "review_list.json").write_text(json.dumps(out, indent=2) + "\n")
print(f"wrote {a.data / 'review_list.json'}: {len(items)} concepts")
for it in items:
    print(f"  #{it['id']:<6} {it['why']}")
