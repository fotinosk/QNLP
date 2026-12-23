# Project context

Written 2026-12-23 from a full read of the repo's planning docs, result logs, paper source and core code.
Entry point is `/CLAUDE.md`. Paper-specific state is in `docs/PAPER_STATE.md`.
Where a claim comes from a repo document, the document is named so you can check it.

---

## 1. What the project is

**Claim.** A vision–language model whose two towers are both tensor networks, trained from scratch with no
pretrained parameters, is competitive with DisCoCLIP and beats it on ARO. DisCoCLIP
tensorises only the text side; its image tower is a frozen CLIP ViT-B/32.

**Structure idea.** Contraction order is set by the input's structure, not learned:
- text: contract word tensors along the sentence's CCG parse (DisCoCat);
- image: contract patch vectors up a spatial quadtree (TTN).

**Model names.** Use these in all prose. The repo's older docs use the codenames on the right.

| name to use | image tower | text tower | repo codename |
|---|---|---|---|
| frozen CLIP image + grammar text (DisCoCLIP-style baseline) | frozen CLIP ViT-B/32 | DisCoCat/CCG | M1 |
| **TTN image + grammar text (ours)** | TTN, from scratch | DisCoCat/CCG | M2 |
| TTN image + frozen CLIP text (mirror) | TTN, from scratch | frozen CLIP text | M3 |
| frozen CLIP image + frozen CLIP text | frozen CLIP | frozen CLIP | excluded from paper |

Other codenames in old docs: **E1** = our code on DisCoCLIP's own released SVO CSVs (suffix `_e1_refdata`);
**E4** = threshold 150 + row-split on our own SVO build; **B1** = the fixed local feature map in the image tower;
**C1–C9** = the CLEVR probe tasks (C8 = frozen-CLIP probe, C9 = bigger tree); **DTTN** = an abandoned image-tower variant.

**History in one paragraph.** The thesis started as a *quantum* image tower investigation (`docs/legacy/llm/research_log.md`,
closed 2026-07-27, 16×16 training ceiling). It moved to CLEVR probes of a classical TTN, then to the full VLM
(ARO, SVO-Probes, COCO). COCO retrieval never rose above chance (text tower has one tensor per word-type symbol;
~5 occurrences per symbol at COCO scale). The project then pivoted to a controlled comparison against DisCoCLIP on
its own benchmarks (Sep–Oct 2026), which is what the paper reports.

---

## 2. Architecture

### Text tower — `qnlp/discoviz/models/einsum_model.py` (`EinsumModel`)
- lambeq `BobcatParser` → CCG diagram per caption → einsum. Each (word, CCG type) is a learned tensor; rank = number
  of atomic types. Higher-rank tensors are decomposed as MPS with bond dim 10; wire dim (embedding) 512.
- Parsing is expensive and cached. Compiled diagrams live in an LMDB (`*.mdb`, gitignored) keyed by SHA-256 of the sentence.
  **The LMDB has lost entries** (see `docs/RESULTS.md` §4b); datasets built from it can silently shrink.
- Captions are lemmatised first (`pyinflect` must be imported or the spaCy `._.inflect` extension is missing).
- The text tower runs a Python loop per sentence (a different einsum each). It cannot be batched on GPU.
- Parameters grow with vocabulary: ARO 15.9M (2,719 symbols), SVO 3.1M (260 symbols; 1.66M / 167 on DisCoCLIP's data), SugarCREPE 20.2M (1,324 symbols).
- `use_weight_norm` (Frobenius rescale per symbol) default True. `non_linear_contractions` adds `x + γ·GELU(x)`; the
  paper uses linear contractions everywhere except one Discussion paragraph.
- Frozen CLIP text alternative: `qnlp/discoviz/models/clip_text_model.py`, chosen by `TEXT_MODEL_TEXT_BACKBONE=clip`.

### Image tower — `qnlp/discoviz/models/image_model.py` (`TTNImageModel`), `cp_node.py`
- 64×64 input, 4×4 patches → 16×16 grid → 4-level quadtree; each node maps 4 children → 1 via a CP-decomposed rank-5
  tensor (`CPQuadRankLayer`), bond dim doubling 64→1024 per level, RMS-norm + learned gain, dropout 0.3.
- **The paper's tower** = fixed local feature map (B1: per-pixel `(cos πv/2, sin πv/2)` + one learned linear) + `cp_rank 128`
  + gated positional embeddings. ≈7.1M parameters. Enabled by `IMAGE_MODEL_USE_B1_FEATURE_MAP=true IMAGE_MODEL_CP_RANK=128`.
  **No submit script sets these; they are passed through `qsub -v`**, so grepping `scripts/` will mislead you.
- The B1 map is what makes the TTN trainable on photos: CIFAR-10 0.5168 with it, 0.1574 without (`docs/logs/ttn_cifar_experiments.md`, Wave 1A).
- Plain tower (default env, no B1, cp_rank 32, 2.67M params) was used for the SugarCREPE runs and the 10-epoch ARO appendix runs.
  An ARO rerun with the matched tower exists for SugarCREPE (`docs/logs/acl_results_log.md`, "SugarCREPE re-run with the matched image tower").
- Other tower variants (`itn_image_model.py`, `dttn_image_model.py`, `node_variants.py`) are abandoned experiments.

### VLM and losses
- `qnlp/domain/models/vlm/contrastive_vlm.py`: `ContrastiveVLM` = text tower + image tower + per-modality head.
  Heads: `NoOpHead` (L2-norm only), `AlignmentHead` (identity-initialised linear), `MLPProjectionHead`.
  **ARO (paper column) and SVO use `NoOpHead` (no head).** The SugarCREPE and 10-epoch ARO runs use `AlignmentHead`.
- `score_heads.py`: structured score heads (trilinear, born, aggregation…) tried on SVO. All lost to plain cosine. Closed.
- Losses in `qnlp/core/training/losses/`: ARO uses caption-anchored InfoNCE + weighted triplet on the hard-negative caption
  (`contrastive.py`; triplet weight 40000, margin 0.2). SVO uses `image_contrastive.py` (hard negative is an *image*;
  `triplet_weight 0` is the selected value).
- Fixed temperature 0.07 (a learnable temperature collapsed in earlier COCO runs).
- Trainer: `qnlp/core/training/trainer.py` (early stopping on `hard_neg_acc`, best-checkpoint reload, final test eval).

---

## 3. Benchmarks and protocols

| benchmark | what is scored | notes |
|---|---|---|
| **ARO** (attribution, relation) | pick the true caption over a word-order/attribute-swapped one for an image | Uses DisCoCLIP's own image-grouped 70/15/15 split (`load_aro_to_atlas.py` ingests their JSON). n=8,088 test. Published DisCoCLIP Compact: 70.01 / 55.81. |
| **SVO-Probes** (subj/verb/obj neg) | pick the true image over a negative image for one caption | 1,833–1,848 test rows. Published Compact: 83.55. |
| **SVO-Swap** | one image, two captions (subject↔object swap) | **95 items; 1 item = 1.05 points.** Differences under ~5 points are noise. |
| SugarCREPE (trained on it, not zero-shot) | true vs hard-negative caption | Not in the COLING main results. 673/229/209 train/val/test pairs at word-freq threshold 42; 2,284/796/700 at 10. |
| Winoground | — | Not scored. A coverage analysis shows only 23 of 392 compilable pairs (5.9%) are in ARO's (word, CCG-type) vocabulary. `qnlp/scripts/winoground/coverage_analysis.py`. |
| MNIST, CIFAR-10, CLEVR (attributes, relations, binding) | image-only probes | `qnlp/image_tower/classification/`. |

**SVO leakage.** DisCoCLIP's released SVO split has 51.6% test-positive-image overlap with train (39.4% by (caption, image) pair).
Our own row-split had 83.9% and produced the withdrawn 91.71. We now train on DisCoCLIP's CSVs directly (`_e1_refdata`,
5,286/1,849/1,848 rows, 95-row swap set), so numbers are comparable to theirs. The overlap should be disclosed in the paper.

**ARO is not a grounding benchmark.** All three models score the same with the image blanked out
(`qnlp/discoviz/diagnostic/image_ablation.py`). SVO-Probes is the one benchmark whose decision needs the image.

---

## 4. Results of record (details and caveats in `docs/RESULTS.md`)

| model | ARO attr | ARO rel | SVO overall | SVO-Swap | MNIST |
|---|---|---|---|---|---|
| DisCoCLIP Compact (published) | 70.01 | 55.81 | 83.55 | 93.68 | — |
| TTN image + grammar text (ours) | 77.63 ᵃ | 60.41 ᵃ | 74.30 ᵇ | 85.26 ᵇ | 98.88 |
| TTN image + frozen CLIP text | 46.55 | 47.89 | 56.31 | 50.52 | — |
| frozen CLIP image (linear probe) | — | — | — | — | 89.01 |

ᵃ Single seed (42). Wave B mean of seeds 43 and 44 is 74.75 / 60.00 (docs/RESULTS.md calls it a 3-seed mean; the run log's reporting decision lists only seeds 43, 44). A same-seed cross-check gave 76.70 / 57.89.
ᵇ Single run, **measured not to replicate**: the same config over 3 seeds is 73.49±1.22 / 81.40±5.79, and the plain
config over 3 seeds is **73.94±0.23 / 80.35±4.97**. The user chose 74.30 knowingly. See `docs/PAPER_STATE.md` §3.

CLEVR (16×16, 5 seeds, `docs/analysis/clevr_clip_vs_tree.md`): TTN with 1,247 params vs frozen CLIP ViT-B/32 (87M):
colour 92.2 vs 89.5, shape 48.6 vs 77.0, material 63.7 vs 85.6, size 97.8 vs 97.7, **relation 63.6 vs 53.5**.
CLIP's relation accuracy stays 50–54% at 16, 32 and 64 px, so its weakness is representational, not resolution.
Binding probe (thesis numbers): TTN 93.2%, 49.3% when patches are shuffled.

---

## 5. What is established (can be said in a paper)

1. **The grammar text tower carries ARO.** Swapping only the text tower for CLIP's drops ARO to below chance (46.55 / 47.89), a ~30-point swing.
2. **ARO does not test the image.** Blank image: 68.60 → 68.62; embeddings collapse (pairwise cosine ≈ 1.0) for every model including frozen-CLIP-image.
3. **The image tower still matters through training.** A frozen *random* TTN tower scores 69.58 / 60.30 (attr/rel) vs trained 77.63 / 60.41: the tower's gradients shape the text side, though the test-time image is unused.
4. **SVO is grounded.** Caption swap drops ours 72.08 → 51.95; image-embedding cosine is 0.03 (TTN) vs 0.73 (frozen CLIP + head).
5. **The TTN is a working image encoder in isolation:** MNIST 98.88 vs frozen CLIP + linear probe 89.01 (CLIP features for digits sit at cosine 0.935). Not parameter-matched; say so.
6. **We lose on SVO by ~10 points** and the cause is data, not capacity or objective: 5,286 rows for a from-scratch tower vs a CLIP pretrained on 400M pairs.
7. **SugarCREPE is a negative result.** Grammar-text models sit at chance at both data scales and memorise (train 0.99 vs test ~0.48); the one arm above chance (CLIP text, 0.67–0.77) is image-blind.

---

## 6. Closed levers — do not re-run without a genuinely new hypothesis

| lever | outcome | where |
|---|---|---|
| SVO optimisation sweep (lr, batch, triplet weight) | only gain: `triplet_weight` 40000→0 (+1.7); selected `image_lr 3e-4, tw 0, batch 64` | STATUS §1b, §1g |
| Capacity reduction (cp_rank 32/64, node tying) | hurts | §1g |
| Wider bond dim | no help (user memory) | — |
| Architectural heads (alignment, MLP, trilinear-gated, born, aggregation, no weight-norm) | none beats baseline over 3 seeds | §1c |
| `image_as_anchor` | no gain over 3 seeds (single-seed 89.47 swap was luck) | §1c |
| SVO data scale (5,286→14,612 rows, six thresholds) | flat, 71.7–75.2 | §1d, §4b |
| Image-side hard negatives (negative resampling, 6.8× diversity) | hurts | §1h |
| Caption-side hard negatives | only 3% yield | §1f |
| Transfer from ARO / CIFAR-pretrained tower | not helpful, user prefers scratch | `docs/logs/svo_experiments.md` |
| Quantum image tower, residuals, ancilla, classical hybrid | closed 2026-07-27 | `docs/legacy/llm/research_log.md` |
| COCO retrieval | chance; out of scope | `docs/logs/coco_experiments.md` |
| DTTN image tower | abandoned (trails plain TTN) | `docs/plans/paper_experiments_plan.md` |

---

## 7. Code map

Active vs legacy is **not** what `docs/legacy/llm/context.md` says. The ARO/SVO paths import the models from `qnlp/discoviz/` (called "legacy" there).

```
qnlp/
  constants.py                  paths (datasets_path, checkpoints_path, atlases_path), env-driven
  core/
    data_engine/                atlas ingestion → processing (lemmatise, CCG compile → LMDB) → dataset_creator
    training/                   trainer.py, losses/, batch_utils.py
    non_linear_contraction/     path search for gated-GELU contractions
  discoviz/
    models/                     einsum_model.py (text), image_model.py + cp_node.py (image), clip_*_model.py, node_variants
    diagnostic/                 image_ablation.py, image_side_eval.py, aro_scoring_check.py, ckpt_load_check.py, probes
  domain/
    datasets/                   dataloader.py, dataset.py (collect_symbol_sizes), aro/, svo/
    models/vlm/                 contrastive_vlm.py, score_heads.py
  scripts/
    aro_contrastive/            run.py, config.py (env prefix ML_), step.py, evaluate.py, reeval_checkpoint.py
    svo/                        run.py, config.py (SVO_ML_), step.py, build_*.py dataset builders, reeval_checkpoint.py
    sugarcrepe_full/            run.py, create_train_dataset.py (SUGARCREPE_PREP_*)
    winoground/                 coverage_analysis.py, synonym search
    coco_*                      COCO pipelines (out of scope)
    collect_results.py          scrape job logs → CSV keyed by job id (use this for any table cell)
  image_tower/classification/
    clevr/                      run_c1…c9, README.md, CLUSTER.md
    quantum/                    results/*.json (c3/c4 classical arms, c8, c9), deprecated/ (archived, linted out)
    mnist_probe.py, ttn_supervised_probe (in discoviz/diagnostic)
scripts/submit_*.sh             ~90 SGE submit scripts; config passed via `qsub -v`
```

Config env prefixes: `ML_*` (ARO), `SVO_ML_*` (SVO), `IMAGE_MODEL_*`, `TEXT_MODEL_*`, `QNLP_SEED`, `SVO_PREP_*`, `SVO_AUG_*`, `REF_*`, `ABL_*`.
Config classes are pydantic-settings; **ARO's `use_non_linear_contractions` defaults to True and `use_alignment_head` to True**, SVO's to False.
Each experiment's `run.py` prints a `TRAINING RUN — START` banner and final report block that `collect_results.py` parses.

Lint: `ruff` (line length 120, rules E/F/I), `.pre-commit-config.yaml`. `deprecated/` dirs are excluded on purpose.

---

## 8. Document map

| file | role | trust |
|---|---|---|
| `docs/RESULTS.md` | **source of truth for numbers**, closed levers, withdrawn figures (last updated 2026-10-08) | high; §1 table + §1b–1i |
| `docs/CLUSTER_RUNBOOK.md` | how to run on the cluster, log parsers, traps | high |
| `docs/plans/coling_short_paper_plan.md` | the 4-page plan and decisions | high for decisions; its tables predate the final SVO numbers |
| `docs/logs/acl_results_log.md` | chronological: ablations, SugarCREPE, MNIST, image-side eval, frozen-random control | log; header warns it contains withdrawn figures, but ablation/MNIST/SugarCREPE sections are the evidence base |
| `docs/logs/coling_run_log.md` | chronological SVO/ARO wave log | log; many withdrawn numbers |
| `docs/plans/coling_experiment_plan.md` | the Wave A/B/C plan | historical |
| `docs/plans/acl_paper_plan.md` | earlier 5-page framing | superseded |
| `docs/plans/paper_experiments_plan.md` | Step 1–5 plan; 774 lines, uncommitted | historical, contains withdrawn numbers |
| `docs/logs/svo_experiments.md`, `docs/logs/discoclip_reproduction.md` | reproduction campaign (Sep 2026) | historical; evidence for the split-leakage finding |
| `docs/logs/ttn_cifar_experiments.md` | CIFAR trainability ablations (3.5k lines) | evidence for the B1 feature-map claim |
| `docs/analysis/clevr_clip_vs_tree.md` | C8/C9 results | high |
| `docs/logs/coco_experiments.md`, `HARD_NEG_PI_SWEEP_PLAN.md` (not in tree) | COCO line | out of scope |
| `docs/legacy/llm/*.md` | the quantum/COCO era: spec, research_log, thesis_outline, data-release brief | historical; `docs/legacy/llm/agent_brief.md` is about a *different* COCO data release |
| `paper/thesis/main.tex`, `main-handrolled.tex`, `THESIS_CORRECTIONS.md` | the MSc thesis (Aug 2026) | `main-handrolled.tex` is newer (24 Aug). Quantum-heavy; predates the DisCoCLIP comparison |
| `paper/submissions/coling2027/` | the desk-rejected paper, frozen | as submitted |
| `paper/next/` | working draft, split into sections/ and tables/ | current paper source |
| `paper/claims.md` | each paper number → job id → source | audit of 2026-12-23 |

---

## 9. Cluster and data facts

- Project dir `/SAN/intelsys/discoviz/fotinos/QNLP`; env `/SAN/intelsys/discoviz/envs/qnlp311`. Data is not shared: rsync up before use. SSH via `knuckles` → `vic`. SGE (`qsub`, `qstat`, `qmod -cj` for `Eqw`).
- Memory: ARO jobs need `tmem=64G` (OOM-killed at 32G). SVO 32G. Only one CCG-compiling job at a time (the diskcache SQLite corrupts over NFS). Node `arbuckle` lacks AVX (polars needs `polars[rtcompat]`).
- Local `data/` is outdated relative to the cluster. `data/datasets/*` is gitignored. `mlflow.db` is 626 MB and gitignored.
- A sibling repo `~/Desktop/Dev/discoclip` holds DisCoCLIP's reference implementation. Read it rather than guessing protocol details.
- Seeds: `QNLP_SEED` env (read in `qnlp/utils/seeding.py`; previously hardcoded to 42).

## 10. Git state (2026-12-23)

Branch `thesis/quantum-image-tower`. Last commit 2026-09-24. Since then, ~10 modified files and a large set of untracked
planning docs, scripts, `paper/submissions/coling2027/` and `paper/thesis/` build artefacts are **uncommitted**. Nothing has been committed or pushed
this session. Ask the user before committing; `paper/thesis/*.aux/.bbl/.pdf` and `_minted/` should be gitignored, not committed.
