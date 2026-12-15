# Next direction: SAE concepts vs expert glioblastoma regions (BraTS-Path)

Design document. Methods only; results and data stay outside the repository.

## The question

Our SAEs learned about 40,960 concepts per encoder from TCGA-GBM, TCGA-LGG and CCDI-MCI slides with
no labels. We named a few of them by eye. This direction asks whether they mean anything a
neuropathologist would recognise, and whether that meaning is causal:

| | Question | Evidence |
|---|---|---|
| **Q1 Alignment** | Do single concepts pick out the nine expert-defined BraTS-Path regions? | Per-concept AUROC on held-out slides, with labels used only for evaluation |
| **Q2 Encoder** | Is the alignment different for Virchow2 and UNI2 (and a third encoder)? | The same test per encoder, with a bootstrap by patient |
| **Q3 Causality** | If we turn an aligned concept up or down, does the tissue change towards that region? | Emb2Img steering with dose-response, specificity and random-direction controls |
| **Q4 Guidance** (secondary) | Does using some labels during training give better concepts, or does it only copy the labels? | A guided arm compared with the unsupervised arm on locked held-out slides |
| **Q5 Expert** | Does a pathologist, blinded to everything above, name the same thing? | A structured, blinded rating of tiles and steering strips |

Together these give three independent kinds of evidence:
- agreement with held-out expert labels (Q1, Q2);
- intervention (Q3);
- blinded expert judgement (Q5).

Q4 then tests whether label guidance helps.

## What carries over from the report, and corrections to the planning conversation

- **The model is a TopK SAE, not a VQ-VAE.** A patch's "concept profile" is its sparse code: 30
  active concepts out of 40,960 (Virchow2 CLS, 32x, k = 30). We use the trained SAEs as they are. They
  are the object being tested.
- **Emb2Img makes images.** It is a diffusion decoder conditioned on the Virchow2 CLS, so steering can
  generate, re-encode and re-score. `scripts/concept_steer.py` already does this. The new work adds the
  controls.
- **Keep the report's recipe:** split by patient 80/10/10, no z-scoring, Virchow2 CLS (1,280-d). The
  planning conversation suggested 70/15/15 and z-scoring. Both differ from what we trained and
  reported, and z-scoring is already an ablation.
- **BraTS-Path labels are for evaluation in the main arm.** A match between concepts and labels is
  evidence only if the labels never shaped the concepts.
- **We do not use generated tiles as evidence of labels.** Generated images are used for intervention
  (Q3) and for human review (Q5) only. Labels and alignment always come from real patches.

## BraTS-Path facts that shape the design

Checked on the BraTS-Lighthouse 2025 Synapse task page and in arXiv 2405.10871:
- **2025 release (QC-final 26 June 2025):**
  - training: 824,663 labelled patches from 192 slides;
  - validation: 298,533 patches from 18 slides, no labels;
  - test: 600,000+ patches from 40 slides, hidden.
  - Formats: lossless PNG and JPEG at quality 90.
  - The 2024 release is smaller.
- **Nine classes:** CT cellular tumour, PN pseudopalisading necrosis, MP microvascular proliferation,
  NC geographic necrosis, IC cortex infiltration, WM white-matter penetration, LI leptomeningeal
  infiltration, DM dense macrophages, PL lymphocytes. A "background" label is used for patches with
  none of them.
- **The source slides are TCGA-GBM and TCGA-LGG, reclassified to WHO 2021 IDH-wildtype glioblastoma.**
  These are the cohorts our SAEs trained on.
- **2026 release (BraTS 2026 Task 5, Synapse syn74274097; checked on its Data page 2026-12-15).** This
  is the one to request: the 2025 Data Access page now says the post-challenge data will move to TCIA,
  and it is not there yet.
  - 1M+ labelled patches from 200+ slides (the Task 5 paper: 1,631,432 patches, 126 patients, 255
    slides), 100,000+ validation patches without labels, 80 unlabelled level-0 .tiff images with tissue
    masks.
  - **WebDataset tar shards:** each sample is a `.jpg` (quality 90) and a `.cls` with one label code 0–9,
    so one label per patch. The code order is not stated on the page; stage 1 assumes the paper's
    order (CT PN MP NC IC WM LI DM PL, then background) and must be checked (gate A0).
  - **A CSV maps each labelled patch to a patient (0–125) and a slide (0–254).** These IDs are
    anonymous, not TCGA barcodes, but they make the patient split exact.
  - Access: "temporarily not available to non-registered participants"; the challenge has closed.
- **Not documented (checked once the data is downloaded):** patch coordinates, magnification, and the
  class order of the label codes. The 2024 paper describes 512 × 512 px patches whose label refers to
  the central 128 × 128 px.

Three design consequences:
1. **Overlap with our training slides is certain.** That alone does not invalidate Q1, because the SAE
   never saw the labels. It does mean we must know which TCGA slide each patch comes from (stage 3).
2. **Any split must be by patient.** Patches from the same slide are near-duplicates, and slides of one
   patient share tumour and staining, so a patch-level split would leak. Stage 4 uses the organisers'
   patient IDs when the release has them (2026), otherwise the first 12 characters of the recovered
   TCGA barcode, and keeps all of a patient's slides in one split (`--unit slide` is the fallback).
3. **Magnification must be matched** to our tiles: 256 px at 0.5 µm/px (20×), resized to 224.

## Pipeline

Each stage is one `submit.sh brats-<stage>` job (settings as environment variables, like the DBTA
stages). Each stage reads only the previous stage's outputs, so later stages are cheap to rerun.
Stages 0–6 are written (see "Running stages 0–6" below); 7–10 are not yet.

| Stage | What | New or reused code | TACC |
|---|---|---|---|
| **0 download** | Pull the release with `synapseclient` using a personal access token kept in `~/.synapseConfig` on TACC (`chmod 600`, never in the repo). MD5 check, unpack to `$WORK/brats_path/raw/` | `scripts/brats_download.py` | login node |
| **1 inventory** | Patches from tar shards (byte offsets, nothing unpacked) or image folders; labels from `.cls` codes, a table, folder or file name; organiser patient and slide IDs; class and code counts, image sizes | `scripts/brats_inventory.py` | `gg` |
| **2 embed** | Central crop of the same physical field as our tiles → Virchow2 CLS (+ mean patch), UNI2-h, CONCH; one array job per encoder; parity check against TRIDENT features | `scripts/brats_embed.py` | `gh` array |
| **3 provenance** | Recover each patch's TCGA slide, location and our split (see below) | `scripts/brats_provenance.py` | `gh` |
| **4 split** | Patients → *select* / *report* (and *guide* for Q4), stratified by class mix | `scripts/brats_split.py` | CPU |
| **5 concepts** | SAE codes for every patch with the three seed SAEs per encoder | `scripts/brats_concepts.py` | `gh` |
| **6 align** | Q1/Q2 statistics | `scripts/brats_align.py` | CPU |
| **7 name** | CONCH zero-shot scores of the nine classes, for patches and for each concept's top tiles | new `scripts/brats_conch.py` | `gh` |
| **8 decoder** | Emb2Img fine-tuned on BraTS-Path *select* slides | `src/picasso/emb2img/pairs.py` + image-folder source | `gh` |
| **9 steer** | Q3 with controls | extend `scripts/concept_steer.py` → `steer_eval` mode | `gh` |
| **10 review** | Blinded packet for the pathologist | reuse `demo/review.py`, `demo/make_review_list.py` | local |

### Stage 3: provenance recovery (the key enabler)

All patches come from TCGA slides whose tiles we have already embedded, so each patch can be matched
back to its slide by nearest-neighbour search. This needs no metadata from the organisers. With the
2026 organiser slide IDs it is no longer needed for the split, but it is still the only way to know
whether the SAE trained on a patch's slide, and where on the slide the patch lies.

- **Method:** take each patch's Virchow2 class token from stage 2 and search the TCGA part of the
  embedding store for its nearest tiles (exact cosine search on the GPU).
  - A match counts when the top-1 cosine is above τ **and** most of the top 10 neighbours come from one
    slide.
  - Each organiser slide is then decided by a majority vote over its assigned patches
    (`organiser_slide_votes.csv`), which also labels patches that did not pass τ on their own. Checks
    in `summary.json`: vote shares, organiser slides that land on the same TCGA slide (should be
    none), organiser patients whose slides vote for different TCGA patients (should be none).
  - UNI2 features (1,702 slides) are the fallback for slides that have no Virchow2 features.
- **Calibrating τ with a null:** the TCGA slide images are no longer on TACC, so shifted tiles
  cannot be cut. Instead, store tiles are searched with their whole slide left out. Their best cosine
  is what a chance match with another slide reaches, and τ is its 99th percentile. A patch whose slide
  is missing from the store therefore passes τ only 1% of the time.
- **The magnification also falls out of this** (`submit.sh brats-pilot`). Matching 2,000 patches at
  the 0.5 and the 0.25 µm/px interpretation tells us which one is right: the higher assigned share wins.
- **What we get:**
  - a TCGA slide ID per patch (and so a patient for the split when the release has no IDs);
  - our SAE split for that slide, so results can be reported separately for patches from slides the
    SAE trained on and slides it never saw;
  - a location, so concepts can be mapped on the slide for review.
- **Fallback if it fails:** group patches by near-duplicate clustering and split by cluster. Report the
  leakage risk. Skip the within-slide analysis.

### Stage 6: alignment statistics (Q1, Q2)

- **Unit:** one patch. Activation = the concept's SAE code (0 if the concept is not in the patch's top 30).
- **Selection and reporting on separate slides.** The best concept for each class is chosen on the
  *select* slides, and its AUROC is reported on the *report* slides. Choosing the maximum of 40,960
  AUROCs and reporting it on the same data would be biased upwards.
- **Per class, report each of these:**
  1. the AUROC of the best single seed-stable concept (matched r ≥ 0.7 in both other seeds);
  2. a sparse probe with ≤ 5 concepts;
  3. a linear probe on the raw embedding (the ceiling);
  4. a probe on the SAE reconstruction (what the dictionary keeps).
- **Confound controls:**
  - **Within-slide AUROC:** class c against the other classes within the same slide, averaged over
    slides that have both. This removes slide, site and stain effects, since class mix differs
    between slides.
  - **Frequency-matched random concepts** and a **label permutation within slide**.
  - **Confidence intervals** come from a bootstrap over report *patients*.
  - **Overlap:** report patches from SAE-train slides and from SAE-test slides separately (from stage 2).
- **Secondary:** NMI between class and top-1 concept; precision@k retrieval by concept activation.
- **Encoder comparison (Q2):** the same numbers for UNI2, and `brats_align.py --diff` gives the paired
  difference per class with a bootstrap over report patients. Which encoder
  aligns better is a result in itself. Virchow2 reconstructs better (EV 85.2% against 70.2%), but
  whether its concepts also align better is not yet known.

### Stage 8: a BraTS-trained decoder

The current Emb2Img was trained on CCDI-MCI tiles. That creates two problems:
- **its outputs are DUA-private**, so they cannot go into a paper figure or to a reviewer outside the
  agreement;
- **CCDI-MCI is not brain-specific**, so its version of "necrosis" may not look like glioblastoma
  necrosis.

Fine-tuning the existing checkpoint on BraTS-Path patches from the *select* slides fixes both:
- the patches are public TCGA glioblastoma, already expert-curated, and downloaded anyway;
- it is cheaper than training from scratch (the first run plateaued by about 8k steps).

Checks:
- The **gate** is the closed-loop cosine on *report* slides: it must at least match the CCDI model's
  0.621 and is compared with the nearest-real-tile reference.
- The steering in stage 9 uses only *report*-slide tiles, which the decoder never saw.
- Showing generated tiles to the pathologist or in figures depends on the BraTS-Path data terms, which
  are read at download.

### Stage 9: steering with controls (Q3)

For each concept that passes Q1 (about 2 per class):
1. **Inputs:** *report*-slide patches where the concept is off (to raise it) and on (to remove it),
   balanced across classes.
2. **Sweep:** raise at s ∈ {0, 0.5, 1, 2, 4} × the concept's p99 activation. Remove = generate from
   the reconstruction with the concept set to 0. **Hold the noise seed fixed** per tile across the sweep.
3. **Generate, re-embed with Virchow2, re-encode with the SAE.**
4. **Measures:**
   - **Round trip:** Spearman ρ between s and the re-encoded activation of the concept.
   - **Specificity:** change in the target concept relative to the L2 change of all other concepts,
     and the number of other concepts switched on or off.
   - **Label shift:** a 9-class probe trained on real *select* embeddings, applied to the generated
     tiles. Does P(class) move towards the class the concept aligned with?
   - **Controls:** the same sweep along (a) random unit directions of the same norm, and (b) random
     concepts of matched frequency. A concept must beat at least 95% of the controls.
   - **Baseline:** s = 0 from the reconstruction (the unedited round trip). This shows how much error
     the decoder alone adds.

### Q4: the guided arm (only after Q1 is answered)

- **The cheapest guided version needs no retraining:** a sparse logistic readout from SAE codes to
  classes, fitted on *guide* slides. It answers "how much label signal is already in the concepts".
- **A supervised SAE comes next only if the readout falls well short of the raw-embedding probe.**
  - It is retrained with an auxiliary loss that ties a small, reserved set of latents to BraTS classes,
    using *guide* slides only.
  - It is compared on locked *report* slides and in the blinded review.
- **The locked patient list lives on TACC** (`split/split_units.csv`). Its sha256, printed by stage 4,
  is recorded in `EXPERIMENTS.md`. The list
  itself is never in the repository, because the rule is that no data goes on GitHub.

### Stage 10: pathologist review (Q5)

- **Packet, chosen before any result is seen** (about 40 concepts):
  - the top 2 aligned concepts per class;
  - 10 stable, frequent concepts with no alignment;
  - 4 random concepts.
- **Each concept shows:**
  - 16 top real tiles and 16 random tiles;
  - a steering strip, if the decoder's outputs may be shown.
- **Blinding:** the reviewer does not see concept names, aligned classes, the arm, or our impressions.
- **Structured form** (the demo review mode already writes a CSV):
  - meaningful and consistent, each on a 1–5 scale;
  - the closest BraTS class, or "other" with free text;
  - for strips, what changes from left to right.
- **With two raters, report Cohen's κ.** Ask the lab whether an IRB determination is needed for expert
  ratings of public images.

## Encoders

| Encoder | Role | Status | Cost to add |
|---|---|---|---|
| Virchow2 | Main; SAE + Emb2Img | have both | none |
| UNI2-h | Main comparison; SAE | have the SAE; no Emb2Img | none for Q1/Q2 |
| CONCH (v1, or CONCH-Z) | Naming check: patch × class-prompt scores. CONCH v1.5 has no public text tower; CONCH-Z adds one | gated; **needs an institutional email on the HF account** | 1 GPU-h on patches |
| Phikon-v2 | Open, reproducible third SAE | non-commercial licence | SAE needs TCGA tiles re-embedded |
| H-optimus-1 | Strong pure-vision third SAE | gated; access requests reportedly go unanswered for months | do not plan on it |
| Prov-GigaPath | Slide-context concepts (infiltrative edge) | gated, research-only | later |
| ImageNet ViT-L | Shows what pathology pretraining adds | open | as Phikon-v2 |

**A third-encoder SAE is phase 2.**
- A fair comparison trains every SAE on the same tiles. Our TCGA slides are no longer on TACC: only
  TRIDENT features for Virchow2 and UNI2 remain.
- So a third encoder needs the TCGA-GBM/LGG slides downloaded again from GDC (open access; measure the
  size first). The tiles are then embedded through TRIDENT with the same coordinates.
- Q1 and Q2 do not wait for this.

## Repository and TACC layout

This follows the existing pattern (`dbta.sbatch`, `submit.sh dbta-<stage>`):

```
scripts/brats_common.py           classes, label parsing, shard loading, bootstrap and AUC helpers, dry-run encoder
scripts/brats_download.py         stage 0 (synapseclient; token read from ~/.synapseConfig or SYNAPSE_AUTH_TOKEN)
scripts/brats_inventory.py        stage 1
scripts/brats_embed.py            stage 2 (+ --parity, gate E1)
scripts/brats_provenance.py       stage 3
scripts/brats_split.py            stage 4 (writes the split on TACC, prints its sha256)
scripts/brats_concepts.py         stage 5
scripts/brats_align.py            stage 6 (+ --diff for Q2)
slurm/brats.sbatch + submit.sh    brats-download, brats-models, brats-pilot, brats-parity, brats, brats-<stage>
scripts/brats_conch.py            stage 7 (not yet written)
scripts/concept_steer.py          stage 9 (to extend: --controls random,matched and the label-shift probe)
src/picasso/emb2img/pairs.py      stage 8 (to extend: image-folder source next to slide source)
docs/brats_path_plan.md           this file
EXPERIMENTS.md                    gates, job ids, pass/fail
```

**Storage:**
- the raw release goes in `$WORK/brats_path/raw` (not purged); stage outputs go to
  `$OUTPUT_ROOT/brats` (back them up to `$WORK` if `OUTPUT_ROOT` is on `$SCRATCH`);
- job scratch goes on `$SCRATCH`;
- the HF cache stays in `$WORK/hf_cache`, with `HF_HUB_OFFLINE=1` on compute nodes.

**Keep the current conda env.** Moving to Apptainer was suggested, but the env works and moving now
adds risk without changing any result.

**Embedding-parity check (`submit.sh brats-parity`):** before stage 2 runs at scale, re-embed 2,000
tiles of slides that are still on TACC (CCDI) through the new path. Cosine to the stored TRIDENT
features must be ≥ 0.99, separately for Virchow2 and UNI2. Optionally compare PNG and JPEG embeddings of
1,000 patches to decide which format to use.

## Gates

| Gate | Check | Pass rule |
|---|---|---|
| **A0** | Inventory | Class counts and labels-per-patch known; the label-code order confirmed from the release notes (per-code counts match the published class counts); µm/px estimated |
| **P1** | Provenance | τ at the 99th percentile of the own-slide-left-out null; ≥ 90% of patches assigned to a slide, or (2026, organiser slide IDs) ≥ 90% of organiser slides voted with share ≥ 0.9 and no two organiser slides on one TCGA slide |
| **E1** | Embedding parity | Cosine ≥ 0.99 to TRIDENT on 2,000 tiles |
| **G10** | Alignment | For PN, NC and MP: a seed-stable concept with *report*-slide AUROC ≥ 0.85, within 0.1 of the raw probe |
| **G10b** | Not a slide effect | Those concepts keep within-slide AUROC ≥ 0.75 |
| **G15** | BraTS decoder | Closed-loop cosine on *report* slides ≥ 0.62 |
| **G8′** | Steering | ρ ≥ 0.8; beats ≥ 95% of random-direction and matched-concept controls; label shift in the aligned direction; required for ≥ 2 of the tested concepts. Otherwise report it as a negative result |
| **G16** | Expert | κ reported; aligned concepts are rated more meaningful than random ones (one-sided Mann-Whitney U test) |

## Outlook: what this turns into

- **Paper claim if Q1–Q3 pass:**
  - Concepts learned without labels from glioma slides recover expert-defined glioblastoma
    sub-regions, without the slide or site as a shortcut.
  - Turning those concepts up or down moves generated tissue towards the matching region.
  - Encoders differ in how well their concepts align, not only in how well they reconstruct.
  - The novelty would be held-out expert labels combined with controlled intervention. This must be
    checked against PICASSO and the closest SAE work (Šmída & Benešová, arXiv 2610.40905) before we
    claim it.
- **If Q1 fails** (no single concept aligns, but the sparse probe works): the classes are spread over
  several concepts. That points to concept groups and the guided arm (Q4) as the next step, which is
  still a reportable finding about SAE granularity.
- **If Q3 fails** while Q1 passes: alignment is correlational. The decoder, not the concept, is the
  likely bottleneck; the unedited round-trip baseline shows which one it is.
- **Paediatric bridge:**
  - Concepts validated on adult glioblastoma become the tested vocabulary for DBTA's paediatric
    types and, once dbGaP access arrives, for CCDI diagnoses.
  - That links back to the report's title.
- **Independent validation:**
  - Ivy GAP has open H&E slides from a non-TCGA centre, with anatomic region annotations that overlap
    these classes (leading edge, infiltrating tumour, cellular tumour, pseudopalisading cells,
    microvascular proliferation, necrosis).
  - It tests the same concepts with no TCGA overlap. It takes longer to prepare, so it is phase 2.

## Order of work (from the day the data is on TACC)

| Week | Stages | Decision point |
|---|---|---|
| 1 | 0–6 for Virchow2 and UNI2 | G10/G10b: are there aligned concepts to steer? |
| 2 | 7–9 | G15, G8′: is the alignment causal? |
| 3 | 10, then Q4 if Q1 was partial | G16; whether a supervised SAE is worth training |
| later | third-encoder SAE, Ivy GAP, DBTA and CCDI transfer | |

## Running stages 0–6 on TACC

From the repository root on Vista, after `git pull`:

```bash
bash slurm/submit.sh brats-models                                        # once: Virchow2 + UNI2-h weights
BRATS_ENTITY=syn74274097 DOWNLOAD_ARGS=--list bash slurm/submit.sh brats-download      # BraTS 2026 project
BRATS_ENTITY=<Task 5 folder id from the listing> bash slurm/submit.sh brats-download   # tars stay packed
bash slurm/submit.sh brats-inventory                                     # then read $OUTPUT_ROOT/brats/inventory.json
# if the release notes give another code order:
#   INVENTORY_ARGS="--class-order <code 0>,<code 1>,...,BG" bash slurm/submit.sh brats-inventory
ENCODER=virchow2 bash slurm/submit.sh brats-parity
ENCODER=uni2 bash slurm/submit.sh brats-parity                           # gate E1 for both
bash slurm/submit.sh brats-pilot                                         # 0.5 vs 0.25 um/px; set UM_PER_PX
bash slurm/submit.sh brats                                               # Virchow2: embed -> provenance -> split -> concepts -> align
ENCODER=uni2 bash slurm/submit.sh brats-embed
ENCODER=uni2 DEPEND=<embed job> bash slurm/submit.sh brats-concepts
ENCODER=uni2 DEPEND=<concepts job> bash slurm/submit.sh brats-align
```

(`brats` also reruns inventory; skip it with the single stages if inventory is done.) The Synapse
token and Hugging Face login are entered by you on TACC, never in the repository.

**Tested so far: a local dry run only.** Fake release: 700 patches of 512 px at 0.5 µm/px cut off-grid
from the public demo slide, labelled by a planted colour rule. Fake store: 1,500 tiles in 10 fake
slides. The encoder was replaced by `--dry-run`. Results:
- every stage ran, including shards, the paired `--diff` and the built-in check of the sparse AUC
  against a plain AUC;
- assigned patches were 98% on the correct source slide (the dry-run encoder is weak, so only 7.6%
  passed τ);
- with shuffled labels, report AUCs fell back to 0.46–0.59 while select AUCs stayed inflated at
  0.56–0.67. This shows why choosing and reporting use different slides.

**Second dry run, 2026 layout (synthetic):** 3 WebDataset shards (397 labelled 512 px JPEG patches
with `.cls` codes) from 8 fake TCGA slides of 4 patients, a patch → patient/slide CSV with shuffled
anonymous slide numbers, an unlabelled validation shard and a large `.tif`. Inventory read the
shards by offset (validation recognised, the `.tif` listed and not taken as patches), embedding read
the patches from inside the tars, provenance assigned 100% and the organiser-slide vote matched the
true TCGA slide for every patch (no shared slides, no patient conflicts), the split kept each patient
in one split, and alignment reported AUCs for SAE-train and held-out patches separately. The fake
slides are far easier to tell apart than real ones, so this tests the plumbing, not P1.

Not yet tested: Synapse, the real encoders and parity (needs TACC), and real data volumes.
