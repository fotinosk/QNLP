# Final experiment plan — COLING short paper

**Status:** proposed 2026-10-07. This is the definitive run; everything before it
becomes appendix or is discarded. Results land in `docs/logs/acl_results_log.md`.

**Principle:** every number must be directly comparable to the DisCoCLIP paper.
Their protocol is the reference frame. Our changes are introduced as one labelled
configuration, not smuggled in.

**Reference implementation:** `~/Desktop/Dev/discoclip` (sibling of this repo) —
read it rather than guessing whenever a protocol detail is in doubt.

---

## P0 — Protocol extraction (desk work, blocks everything)

Read their repo and write the answers down before any run.

| # | question | where |
|---|---|---|
| P0.1 | Exact SVO hyperparameters | `configs/svo_default.yaml` |
| P0.2 | Exact ARO hyperparameters | `configs/aro_default.yaml`, `configs/experiments/aro_baseline.yaml` |
| P0.3 | **How the ARO train/val/test split is built** | `scripts/split_aro.py` |
| P0.4 | Does their model have a projection head? How is CLIP's 512 matched to the text space? | model definition + `train_aro.py` / SVO trainer |
| P0.5 | Eval definitions — SVO-Probes, SVO-Swap, ARO attribution/relation | `test_aro.py`, SVO test script |

### P0 RESULTS (2026-10-07) — protocol confirmed from their repo

`configs/svo_default.yaml` and `configs/aro_default.yaml` are **identical** on
every training setting:

| setting | their value | our knob | match |
|---|---|---|---|
| embedding_dim / bond_dim | 512 / 10 | `*_ML_EMBEDDING_DIM` / `_BOND_DIM` | ✅ defaults already |
| batch_size | 64 | `*_ML_BATCH_SIZE` | ✅ set it |
| learning_rate | 0.003 | `text_lr` (+`image_lr` when a tower trains) | ✅ set it |
| weight_decay | 0.01 | `text_weight_decay` | ✅ set it |
| epochs / patience | 10 / 5 | `MAX_EPOCHS` / `PATIENCE` | ✅ set it |
| temperature | 0.07 | `TEMPERATURE` | ✅ default |
| **hard_neg_loss_weight** | **0** | `TRIPLET_WEIGHT` (ours defaults 40000) | ⚠ must set 0 |
| reader | `bobcat` | our CCG pipeline | ✅ same |
| seed | 42 | — | needs P1.1 |

**P0.4 — no projection head.** `models/tn_models.py` has no `Linear` anywhere;
`EinsumModel` output is compared directly against CLIP embeddings, both 512-dim.
So headless is correct, and our `use_alignment_head=False` default matches.

**P0.5 — loss is plain InfoNCE** (`models/criteria.py`), temperature 0.07, no
triplet/hard-negative term at weight 0.

**Their image tower is a precomputed CLIP ViT-B/32 embedding lookup**
(`image_lookup_path: clip_ViT-B-32.pt`), not a live model.

**P0.3 — their ARO split is image-grouped 70/15/15**
(`create_train_val_test_split`, `train_size=0.7`, `random_state=42`):
`train_test_split` over unique `image_id`s, then the val/test half split again.
VGA and VGR are split against the *same* image partition and then combined. So
their ARO has **zero image overlap** between train and test.

⚠ **Two gaps to check before the gate:** (a) how our ARO split is built — if it
is row-based, we leak where they do not; (b) `ARODataset(crop=True)` crops each
image to its region box, which our pipeline may not do.

---

## P1 — Code prerequisites

| # | item | why | time |
|---|---|---|---|
| P1.1 | `QNLP_SEED` env read inside `set_seed()` | currently hardcoded to 42 — "5 seeds" would be 5 identical runs | 10 min |
| P1.2 | SVO-Swap set built from **their** test rows | otherwise 93.68 is not a comparable target | 30 min |
| P1.3 | Port their ARO split (per P0.3) | makes ARO as comparable as SVO; removes the "our split differs" caveat | 1–2 h |
| P1.4 | Results collector: one CSV keyed by job id | every table cell traceable; stops the sampled-vs-full confusion recurring | 30 min |

---

## Wave A — launch together (parallel)

All on their data and splits. ~46 jobs.

| id | arm | protocol | seeds | runs | purpose |
|---|---|---|---|---|---|
| **A1** | frozen CLIP image + grammar text | theirs | 5 | 5 SVO + 5 ARO | **THE GATE** — reproduction of Compact |
| A2 | TTN image + grammar text | theirs | 5 | 5 + 5 | our model under their exact protocol (appendix row) |
| A3 | TTN image + CLIP text | theirs | 5 | 5 + 5 | image tower vs strong text encoder (appendix row) |
| A4 | TTN image + grammar text | sweep | 1 | 16, SVO **val** only | image_lr {3e-3, 1e-3, 3e-4, 5e-5} × wd {0.01, 0.05} × {head on, off} |

**Gate on A1:** within ~2 points of SVO 83.55 / Swap 93.68 / ARO 70.01 / 55.81.
A2/A3 numbers are expected to be low — their settings assume only the text tower
trains. That is what Wave B is for.

**A4 selects on validation only.** Test is never consulted for the choice.

---

## Wave B — our configuration (after A4 picks settings)

Same data and splits as Wave A. Changes: our hyperparameters, alignment head,
B1 feature map, cp_rank 128 — introduced together as one labelled configuration.
The baseline is **not** re-tuned: their published hyperparameters are their tuning.

| id | arm | seeds | runs | note |
|---|---|---|---|---|
| B1 | TTN image + grammar text | 3 | 3 SVO + 3 ARO | the headline row |
| B2 | TTN image + CLIP text | 3 | 3 + 3 | mirror ablation |

12 runs. ARO at the 100-epoch budget is the long pole (~12 h/run), so launch all
six ARO jobs simultaneously.

---

## Wave C — grounding ablations (eval only, after B)

Run on the final checkpoints, **full test sets — no 512-row sampling**.

| diagnostic | benchmark | what it establishes |
|---|---|---|
| blank image / shuffled image | ARO | whether the score uses the image at all |
| caption swap | SVO | whether the decision is a real caption↔image match |
| image embedding spread | both | whether the tower collapsed to a constant |

~6 evals, ~10 min each.

---

## Contingencies

### A1 gate fails (any target off by >2 points)

Try in order, cheapest first. Their repo is the reference at every step.

| # | action | catches |
|---|---|---|
| 1 | Verify plumbing: row counts, symbol count (~167–171 vs their 171), param count (~1.66M vs their 1.68M), test-split identity | wrong data rather than wrong training |
| 2 | lr sweep {0.001, 0.003, 0.01}, 1 seed | their single reported lr mapping onto our `text_lr` |
| 3 | Budget 30 epochs / patience 10 | undertrained under our optimiser |
| 4 | Alignment head on | if P0.4 shows they project |
| 5 | `use_weight_norm` off; temperature {0.05, 0.1}; batch {32, 128} | residual optimiser differences |
| 6 | Diff our training step against theirs line by line | loss definition, negative construction, normalisation |

**Localisation diagnostic:** compare the per-subset pattern (subj / verb / obj)
against theirs. Object fine but verb low points at the text tower or the CCG
parse, not at training — a different class of problem.

**Stop rule:** the gate is a reproduction with a known correct answer, so
iterating toward it is legitimate. If steps 1–6 all fail, report "our
reproduction reaches X" with the measured gap and the localisation diagnostic,
and proceed — do not block the paper indefinitely.

### Wave B underperforms

**Do not iterate.** Stage B selects on validation and reports whatever comes out.
Tuning until our number beats theirs, with test visible, is fitting the test set.
If our configuration trails, that is the result and the paper says so.

### ARO split can't be ported (P1.3 fails)

Use ours, state it, and expect the ARO gate not to close. If SVO passes and ARO is
off by a few points, that localises the residual to split construction — report
it rather than chase it.

---

## Parallelism and timing

| wave | jobs | wall time | can start |
|---|---|---|---|
| A (A1–A4) | ~46 | ~3 h | after P0+P1 |
| B | 12 | ~12 h (ARO-bound) | after A4 selects |
| C | 6 | ~1 h | after B |

Roughly one day end to end, dominated by the 100-epoch ARO runs in Wave B.

---

## Deliverables

1. One results CSV keyed by job id (P1.4) — every paper cell traceable.
2. Table 2 of the paper: published Compact · our reproduction · our models.
3. Table 3: grounding ablations, full test sets.
4. A protocol-match table from P0 listing anything we could not match.
