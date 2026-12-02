# How the demo relates to PICASSO

PICASSO: Kim, Kaczmarzyk, Savant, Zhao, Koo and Lee, "Dissecting and directing pathology foundation
models", bioRxiv 2026 (doi 10.64898/2026.06.12.731496).

**Status of this file.** The full text has not been read yet (PMC and bioRxiv blocked automated access,
1 Dec 2026). The "Paper" column below comes only from the abstract and secondary pages and is marked
*abstract*. Every paper-specific claim stays **not verified** until it is checked against the PDF
(`docs/picasso_paper.pdf`, kept out of git), with a section or figure number.

Status values: **same** = the same computation as the paper (to be confirmed); **ours** = our addition,
not part of PICASSO; **differs** = PICASSO does something related but not the same.

| Demo element | What the demo does | Paper | Status | Evidence in this repo |
|---|---|---|---|---|
| Data | Brain tumours: TCGA-GBM/LGG and paediatric CCDI-MCI, split by patient | *abstract*: over 120M patches, 32 cancer types | differs (our cohort) | `docs/uni2_ablations.md`, report |
| Encoder input | Virchow2 class token (1,280-d) of 256 px tiles at 0.5 µm/px, resized to 224 px (TRIDENT) | *abstract*: SAE on foundation-model embeddings (Virchow2 per a citing paper); token, tile size and magnification not verified | not verified | `shifted_info.json` (re-embedding vs TRIDENT) |
| SAE | Top-k SAE, 32x (40,960 concepts), k = 30, seed 42, auxiliary loss on | not verified | not verified | `configs/ablations/sae_brain.yaml` |
| Concept activations per tile | Encoder score, top k kept, no clamping; shown exactly in the table, gallery, close-up and slide map | *abstract*: embeddings rewritten as sparse "concept nodes" | same in principle (not verified) | NumPy encoder = torch codes (notebook step 4) |
| Top-activating tiles | The slide's 8 tiles with the highest activation | not verified (standard for SAEs) | not verified | |
| Whole-slide concept map | One painted square per tile, opacity = activation ÷ the concept's 99th percentile on 200,000 held-out test tiles | not verified: no description of concept heatmaps found in the abstract | not verified | `demo/concept_reference.py` |
| Sub-tile shifted-grid map (4 × 4) | Re-embedded shifted tiles; average or deconvolved estimate; held-out-grid check | none found | **ours** | held-out check on the page (README section 4) |
| Attribution inside a tile (16 × 16) | Gradient × activation at block −6, or integrated gradients; masking test | none found | **ours** | masking test on the page (README section 5) |
| Concept descriptions | Visual impressions of top tiles by a non-pathologist (Claude), marked unvalidated | *abstract*: pathologists interpret selected concepts, helped by Emb2Img | **differs** (no pathologist yet) | `descriptions.json` in the data folder |
| Emb2Img series (private) | Class token + s × ref × decoder direction, generated from the same noise; re-encoded scores | *abstract*: counterfactual images by "progressively elevating the concept's strength" with Emb2Img | same idea (scales, model and sampler not verified) | `scripts/concept_steer.py`; our Emb2Img: SD1.5 at 256 px, trained on CCDI tiles only |
| Concept removal | Private panel next to the raise series (`concept_steer.py --mode remove` sets a concept to 0 in the SAE reconstruction) | *abstract*: removing artifact concepts to correct shortcut learning | differs (we only regenerate images; no shortcut-learning test) | `scripts/concept_steer.py` |

To finish this file once the PDF is in `docs/`: fill the "Paper" column with quotes and section or
figure numbers, change each status to same / differs / ours, and record anything in the paper that the
demo leaves out.
