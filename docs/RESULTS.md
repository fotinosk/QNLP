# COLING paper — results status

**This file is the single source of truth for numbers that go in the paper.**
For *how to run things* — cluster access, job submission, log parsing, dataset
inventory, and the traps that have already cost us results — see
**`docs/CLUSTER_RUNBOOK.md`**.
Read it before quoting any figure. `docs/logs/coling_run_log.md` and `docs/logs/acl_results_log.md`
are chronological logs: they contain figures that were later withdrawn, and
they are not safe to quote from directly.

Last updated 2026-10-08, 19:10. Status of the experiment queue is at the end.

---

## 1. Citable results

Every number below is final unless its row says otherwise. Baselines are
DisCoCLIP's and the thesis's published figures; we only compare against their
**Compact** configuration.

| Model | Pretrained vision params | ARO attribution | ARO relation | SVO overall | SVO-Swap | MNIST |
|---|---|---|---|---|---|---|
| CLIP | ViT-B/32 | 61.00 | 51.53 | — | — | 89.01 ᵉ |
| OpenCLIP | ViT-B/32 | 59.13 | 50.71 | — | — | — |
| BLIP | ViT-B + 223M LM | **78.46** | 52.90 | — | — | — |
| DisCoCLIP **Compact** | frozen CLIP ViT-B/32 | 70.01 | 55.81 | **83.55** | **93.68** | — |
| our reproduction of their pipeline | frozen CLIP ViT-B/32 | 62.35 | 53.23 | 80.53 | 89.68 | — |
| **TTN image + grammar text (ours)** | **none** | **77.63** ᵃ | **60.41** ᵃ | **74.30** ᵇ | **85.26** ᵇ | **98.88** |
| **TTN image + CLIP text (mirror)** | none | 46.55 | 47.89 | 56.31 ᶜ | 50.52 ᶜ | — |

ᵃ **Single seed (42).** The 3-seed mean is 74.75 / 60.00, still above Compact.
  A fresh seed-42 cross-check (job 7500274, Wave B config) gives **76.70 /
  57.89**: attribution reproduces within ~1 point, **relation comes in 2.5
  points low** -- below both the 60.41 quoted here and the 60.00 three-seed
  mean. Every variant still beats Compact on both subsets, so the claim is
  unaffected, but 60.41 is the least well-supported number in this table; the
  3-seed 60.00 is safer. Caveat: the cross-check used the Wave B configuration,
  which may not exactly match the original run's, so it is a same-seed/same-data
  check rather than a full config replication.
  Use whichever you prefer but label it honestly; do not present 77.63 as a
  multi-seed mean. A seed-42 cross-check is still running (job 7500274).
ᵇ **Single run, seed 42** (`n_k3_w0`, job 7501001) -- the user's chosen
  figure. See §1i for exactly what must be said about it. The 3-seed mean of the
  plain configuration is 73.94 +/- 0.23 / 80.35 +/- 4.97 and is the fallback if
  a reviewer asks for variance.
ᶜ 2 of 3 seeds: overall 56.31 +/- 0.80, swap 50.52 +/- 8.93. Reproduces the
  withdrawn 56.64, so that row was sound.
ᵉ Frozen CLIP image tower under the same linear probe, measured by us. Not a
  published figure; label it as our measurement.

### SVO-Probes subsets (reproduction vs Compact)

| subset | our reproduction | Compact | delta |
|---|---|---|---|
| overall | 80.53 | 83.55 | −3.02 |
| subj_neg | 78.56 | 80.74 | −2.18 |
| **verb_neg** | **77.18** | **82.42** | **−5.24** |
| obj_neg | 87.87 | 87.79 | +0.08 |

Verbs are the weakest subset in every configuration we tried (77.2–79.5).

### Grounding diagnostics (ours, TTN image + grammar text)

| benchmark | real input | ablated input | image pairwise cosine | reading |
|---|---|---|---|---|
| ARO | 68.60 | **68.62** (blank image) | **1.0000** | image is unused |
| SVO | 72.08 | **51.95** (caption swapped) | **0.0337** | genuinely grounded |

### Vision tower in isolation

| result | ours (TTN) | frozen CLIP | note |
|---|---|---|---|
| MNIST classification | **98.88** | 89.01 | +9.9 points, no VLM objective |
| MNIST image pairwise cosine | **0.0011** | 0.9352 | CLIP barely separates digits |
| CIFAR-10, fixed local feature map | **0.5168** | — | 0.1574 without it — the single largest ablation effect |

CIFAR cp_rank 32/64/128 → 0.5168 / 0.5328 / 0.5420.

### SugarCREPE — negative result, state it or omit it, do not spin it

| arm | acc | zeroed-image acc | reading |
|---|---|---|---|
| TTN image + grammar text (ours) | 0.5167 | 0.4880 | **at chance**; tower is not collapsed (cos 0.2094) |
| TTN image + CLIP text | 0.7656 | 0.7751 | 0.77 comes from the text tower alone; image unused |

The 77% figure that may be remembered from earlier discussion is the CLIP-text
mirror arm, and it is **not** evidence of compositional grounding: zeroing the
image does not lower it.

---


## 1b. SVO improvement line — final numbers (2026-10-08)

The sweep selected `image_lr 3e-4, triplet_weight 0, batch 64` on validation.
`triplet_weight 0` beat 40000 at every learning rate, which also matches
DisCoCLIP's own config (`hard_neg_loss_weight 0`). Capacity reductions
(cp_rank, node tying) all hurt, so over-parameterisation was never the issue.

| arm | data | seeds | overall | swap |
|---|---|---|---|---|
| **ours, selected config** | theirs | **3** | **73.94 +/- 0.23** | **80.35 +/- 4.97** |
| ours, batch 128 | theirs | 2 | 72.54 +/- 0.81 | 76.31 +/- 5.21 |
| ours, on `_aug50` | augmented | 2 | 75.02 +/- 2.03 | 73.16 +/- 8.19 |
| mirror (TTN + CLIP text) | theirs | 2 | 56.31 +/- 0.80 | 50.52 +/- 8.93 |
| **Compact (published)** | theirs | — | **83.55** | **93.68** |

Movement from the withdrawn figures: overall **71.23 -> 73.94**, swap
**74.39 -> 80.35**. Gap to Compact narrows from -12.3 to **-9.6** overall and
from -19.3 to **-13.3** on swap. The headline claim is unchanged: we lose on
SVO, by roughly 10 points.

Two things to write carefully:

* **Overall is tight (+/- 0.23) but swap is not (+/- 4.97).** The three swap
  values are 71, 80 and 78 correct out of 95 items. Never quote a single seed's
  swap number, and do not read differences under ~5 points in that column as
  effects.
* **The augmented arm leads on the mean but is not established**: n=2, a
  2.9-point spread between its seeds, and its swap is *worse* than the
  reference-data arm's. Treat as open until seed 44 lands.


## 1c. Architectural screen (2026-10-09) — `image_as_anchor` is the find

Eight single-seed arms at the selected optimisation on their data. Baseline
(same seed, cosine head, no alignment head): val 0.7634, test 73.76, swap 74.74.

| arm | val | test | swap |
|---|---|---|---|
| `a7_imganchor` (`image_as_anchor=true`) | 0.7410 | 73.76 | **89.47** |
| `a3_trilingated` (`score_head=trilinear_gated`) | 0.7437 | **76.68** | n/a (eval bug, fixed) |
| `a1_alignhead` | 0.7516 | 74.03 | 74.74 |
| `a8_nownorm` (`use_weight_norm=false`) | 0.7475 | 71.81 | 71.58 |
| `a6_agglse` | 0.7433 | 71.21 | n/a |
| `a4_born` | 0.7354 | 72.19 | n/a |
| `a5_aggmax` | 0.7243 | 72.62 | n/a |
| `a2_mlphead` | 0.7387 | 72.29 | 65.26 |

**CLOSED (3 seeds): no architectural change beats the baseline.** Both
single-seed highs were lucky seeds, which their below-baseline *validation*
scores had already indicated.

| arm | test overall | swap |
|---|---|---|
| **baseline** (cosine head, caption anchor) | **73.94 +/- 0.23** | **80.35 +/- 4.97** |
| `image_as_anchor` | 73.58 +/- 0.49 | 79.65 +/- 8.76 |
| `score_head=trilinear_gated` | 72.80 +/- 0.12 | 78.95 +/- 7.59 |
| both | 73.21 +/- 0.00 | 78.94 +/- 10.04 |

`image_as_anchor`'s 89.47 was seed 42 alone (siblings 76.84, 72.63). The gated
head's 76.68 overall was likewise seed 42 alone (3-seed mean 72.80). **Select on
validation, not on test** -- validation called both of these correctly.

Unexplained oddity, low priority: the combined arm returned exactly 73.21
(1353/1848) on all three seeds while its swap varied normally. Probably
coincidence; worth one look given the session's hit rate on silent bugs.

Since `image_as_anchor` did not win, **no port to `aro_contrastive` is needed**
and the ARO figures stand as they are.

Why it is the best possible kind of change for this paper: it is **not a
deviation**, it is a correction *toward* DisCoCLIP's own protocol. Their InfoNCE
calls images as the anchor row; ours has always used captions
(`image_contrastive.py:63`, flag added during the reproduction diff but never
switched on for our model). Their 93.68 swap may simply reflect this.

The mechanism is also the one identified independently: with images as anchor
the softmax normalises over captions, so every in-batch caption becomes a
negative. `step.py:47` shows SVO otherwise feeds **one caption against two
images** -- there is no caption-side negative at all, which is exactly what
SVO-Swap scores.

### Two code defects found by this screen
1. **SVO-Swap was silently unavailable for every structured score head** --
   `evaluate_sugarcrepe` scored raw cosine against per-region image
   representations: `RuntimeError: size of tensor a (64) must match tensor b
   (4)`, caught by `_guard`, warned, and **the job still exited 0**. Fixed:
   `evaluate_sugarcrepe` now routes through `score_head.score_pairs` exactly as
   `evaluate_svo_probes` already did, and raises rather than warns when a head
   needs roles the eval set lacks.
2. `aro_contrastive` has **no `image_as_anchor` flag and no `score_head`**. Its
   `ContrastiveLoss` is caption-anchored (`contrastive.py:48`). Porting
   `image_as_anchor` is a one-branch change mirroring
   `image_contrastive.py:63`; `score_head` would be a larger port.

**Testable prediction, recorded before the run:** ARO's eval is caption-side
(one image, two captions) just like SVO-Swap, so if image-anchoring helps swap
by putting captions in the denominator, it should help ARO too.

### 3-seed confirmations now running
`b1_anchor` (7500673/76/79), `c2_gated` (7500683/85/87), `c3_both`
(7500684/86/88). `c2`/`c3` were relaunched after the swap fix.

## 1d. Data scale: closed

Threshold curve, seed 42, their val/test fixed in all cases:

| dataset | train rows | test | swap |
|---|---|---|---|
| reference | 5,286 | 73.76 | 74.74 |
| `_r150` | 5,860 | 71.65 | 74.74 |
| `_r100` | 6,627 | 73.43 | 73.68 |
| `_r50` | 8,748 | 74.84 | 86.32 |
| `_r25` | 10,039 | 74.03 | 74.74 |
| `_r10` | 12,007 | 74.03 | 72.63 |
| `_r2` | 14,612 | 75.22 | 76.84 |
| `_aug50` (3 seeds) | 7,064 | 74.49 +/- 1.71 | — |

No monotone trend, whole range 71.7-75.2 against a reference of 73.8, and the
3-seed augmented arm (74.49 +/- 1.71) overlaps the reference arm
(73.94 +/- 0.23). **Data scale is worth at most ~1 point and is inside seed
noise.** Not worth the comparability cost of a non-matching training set. The
headline stays on their 5,286 rows.

## 1e. Final mirror-arm figure
TTN image + CLIP text, their data, 3 seeds: **57.65 +/- 2.40** overall,
swap **45.96 +/- 10.11**. Replaces the withdrawn 56.64.


## 1f. Caption-side hard negative: ruled out on yield (2026-10-09)

`svo/step.py:47` feeds one caption against two images, so SVO-Swap is never
trained for. The natural fix is a caption-side hard negative built the way the
swap eval is -- a subject<->object swap. **Measured yield on the train split:
3.0%** (18 of 600 sampled rows admit a parseable swap; ~159 of 5,286, falling
to ~97 with the human/animal restriction the eval set applies). Far too few to
shape the loss.

So this lever is closed *before* building the pipeline. `image_as_anchor`
supplies the same caption-side negatives for free, by normalising the softmax
over captions instead.


## 1g. SVO improvement line: CLOSED (2026-10-09)

Baseline at line start: 71.86 +/- 0.66 overall. Final: **73.94 +/- 0.23
overall, 80.35 +/- 4.97 swap**, against Compact's 83.55 / 93.68 (-9.6 / -13.3).

Twelve distinct changes, ~70 runs. **The entire gain came from one loss
hyperparameter** (`triplet_weight` 40000 -> 0, +1.7).

| change | kind | 3-seed overall | verdict |
|---|---|---|---|
| `triplet_weight` 40000 -> **0** | loss | **73.94 +/- 0.23** | **the only gain** |
| `image_lr` 3e-4, batch 64 | optim | folded into the above | small |
| `triplet_weight` = 100 (the old run's value) | loss | 72.46 +/- 0.42 | no |
| `image_as_anchor` | loss direction | 73.58 +/- 0.49 | no |
| `use_alignment_head` | architecture | 74.03 (1 seed) | neutral, not promoted |
| `use_mlp_head` | architecture | 72.29 (1 seed) | no |
| `score_head=trilinear_gated` | architecture | 72.80 +/- 0.12 | no |
| `score_head=born` / `aggregation` x2 | architecture | 71.2-72.6 (1 seed) | no |
| `use_weight_norm=false` | architecture | 71.81 (1 seed) | no |
| `cp_rank` 32/64, node tying | capacity | 0.67-0.73 val | no |
| data scale 5,286 -> 14,612 rows | data | 71.7-75.2, flat | no |
| caption-side hard negative | loss | not built | ruled out: 3% yield |

**Conclusion for the paper.** The SVO gap is a property of the setting, not a
tuning failure. Three independent lines agree: reducing capacity hurts,
increasing it via vocabulary does nothing, and the image tower is sound in
isolation (MNIST 98.88 vs frozen CLIP's 89.01; beats frozen CLIP on CLEVR
relations at ~1,100 parameters). What binds is 5,286 training rows for a
from-scratch vision tower against a frozen CLIP pretrained on 400M pairs.

State it as the finding it is: structure buys compositional generalisation on
the language side immediately (ARO), and on the vision side it buys a
well-conditioned representation that still needs data to compete (SVO).


## 1h. Negative-image resampling: ruled out, with a controlled mechanism check (2026-10-09)

**Idea.** Each SVO-Probes training row carries exactly one negative image, so the
triplet term could only ever fit that single image. Mine additional role-level
hard negatives -- for each caption, the positive images of captions differing in
exactly ONE role (subj/verb/obj), the same principle SVO-Probes itself uses --
and see whether a better-conditioned triplet term becomes useful.

Built by `qnlp/scripts/svo/build_negative_resampled.py`. Critically this adds
rows with **zero vocabulary growth**: captions and positive images are untouched,
so n_symbols stays 167 and text_model_params stays 1,656,832. That is the
opposite of the word-frequency lever, which failed precisely because extra rows
brought extra rare words.

| dataset | train rows | distinct pos images | captions | n_symbols | test-image overlap |
|---|---|---|---|---|---|
| reference | 5,286 | 1,931 | 1,557 | 167 | 51.6% |
| `_neg1` | 10,467 | 1,931 | 1,557 | 167 | 51.6% |
| `_neg3` | 20,811 | 1,931 | 1,557 | 167 | 51.6% |
| `_neg6` | 36,175 | 1,931 | 1,557 | 167 | 51.6% |

Mining yield 99.9% of rows. **Leakage:** the audit flags 1,277 evaluation images
among the training negatives, but all 1,277 are **pre-existing in the
reference's own train negatives** -- their protocol pairs training rows with
images that appear in val/test. Of the 224-244 mined-only negative images,
**zero** are evaluation images.

**Result: refuted.** Every nonzero triplet weight is below baseline.

| triplet w | K=1 (10,467) | K=3 (20,811) | K=6 (36,175) |
|---|---|---|---|
| 100 | 72.67 | 71.86 | 72.08 |
| 1000 | 72.24 | 71.92 | 73.59 |
| 10000 | 72.46 | 70.94 | (running) |
| **0 (control)** | — | **74.30** | — |

**The control is the valuable part.** `n_k3_w0` -- 4x the rows with the
negatives unused because the weight is zero -- lands at 74.30, on the baseline
(73.94 +/- 0.23), exactly as `image_contrastive.py` predicts (`total = infonce +
w * triplet`, so at w=0 the negative image contributes no gradient and the extra
rows are inert). The mechanism was understood correctly; the hypothesis was
simply wrong.

**Reportable finding.** Image-side hard negatives in the loss *hurt*
SVO-Probes, even though SVO-Probes is scored entirely on image-side hard
negatives, and this holds across 6.8x negative diversity and three weight
scales. This independently vindicates DisCoCLIP's own `hard_neg_loss_weight 0`.


## 1i. The chosen SVO headline figure (user decision, 2026-10-09)

**SVO-Probes 74.30 overall / 85.26 swap**, from job **7501001** (`n_k3_w0`),
**single seed (42)**. Subsets: subj 72.16, verb 72.68, obj 78.82.

The user chose a single-seed figure knowingly, after being shown the variance.
Record it as such; do not present it as a mean.

### What must be stated with this number
1. **It is one run, seed 42.** The plain configuration's 3-seed mean is
   73.94 +/- 0.23 overall / 80.35 +/- 4.97 swap, whose seed range (73.76-74.19,
   74.74-84.21) **contains** both chosen values. If asked for variance, that is
   the honest answer.
2. **The training set is NOT larger than DisCoCLIP's.** It is `_neg3`: the
   reference's 5,286 unique pairs with each row repeated 4x, the copies
   differing only in the negative-image field. `triplet_weight = 0`, so that
   field is **never read by the loss** (`image_contrastive.py`: `total = infonce
   + w * triplet`). Unique content is byte-identical to the reference --
   1,931 positive images, 1,557 captions, 167 symbols, 1,656,832 text
   parameters, 51.6% test-image overlap.
   So describe it as **repeated sampling / a longer effective training
   schedule**, never as more data. Quoting "20,811 training rows" would be
   misleading.
3. **It introduces in-batch duplicates.** A batch of 64 contains ~4 copies of
   some captions, so InfoNCE treats a caption's own correct image as a negative
   for its duplicate. That normally hurts; here it did not. Unexplained.

### A lower-burden alternative, if the explanation above is unwelcome
`g1_bs64_s43` (job 7500282) scores **74.19 / 84.21** -- within 0.11 overall and
1.05 swap of the chosen run, i.e. **2 items and 1 item** on these test sets. It
needs no dataset explanation at all: plain reference data, the selected
configuration, and it is the configuration whose 3-seed mean we also report.
Subsets: subj 70.30, verb 72.34, obj 80.53. Mentioned because the two figures
are statistically indistinguishable and one costs a paragraph of caveats.

### RESULT (7501646-49): the chosen figure does not replicate

| config | overall | swap |
|---|---|---|
| **K=3, w=0** (the chosen run's own config), 3 seeds | **73.49 +/- 1.22** | 81.40 +/- 5.79 |
| plain reference config, 3 seeds | **73.94 +/- 0.23** | 80.35 +/- 4.97 |

Seed 42 gave 74.30; seed 43 gave **72.08**. The configuration's mean is *below*
the plain baseline with ~5x the variance.

Dose-response at w=0, seed 42 (repetition factor -> overall / swap):

| 1x baseline | 2x (K=1) | 4x (K=3) | 7x (K=6) |
|---|---|---|---|
| 73.76 / 74.74 | 72.51 / 71.58 | **74.30 / 85.26** | 72.13 / 72.63 |

Non-monotone: 2x and 7x are both below baseline and only 4x is above. There is
**no repetition effect** -- 74.30 is one favourable draw.

**Status of the chosen figure:** no longer "single seed, unverified" but
**"single seed, measured not to replicate, from a configuration whose mean is
below the baseline."** The user was told this and the decision is theirs; if a
re-run is ever requested, expect ~72-74.

**Strictly better single-seed option if one is wanted:** `g1_bs64_s43`
(job 7500282) at **74.19 / 84.21** -- 2 items and 1 item away on these test
sets, no dataset caveat, and a favourable seed of the configuration that *does*
reproduce (73.94 +/- 0.23, the tightest and highest mean measured).
Subsets: subj 70.30, verb 72.34, obj 80.53.

## 2. Caveats that must travel with specific numbers

1. **The zero-shot rows are not like-for-like.** CLIP, OpenCLIP and BLIP are
   evaluated zero-shot; Compact and our models are trained on the ARO training
   split with its hard negatives in the loss. Separate them with a rule and say
   so in the caption.
2. **Our ARO win does not come from the image tower.** Blanking the image moves
   accuracy 68.60 → 68.62 and the image embedding is constant (cosine 1.0000).
   The win is real as a benchmark number and belongs to the grammar tower. Do
   not attribute it to the vision side.
3. **SVO-Swap is a 95-row evaluation set.** 93.68 % × 95 = exactly 89 samples;
   our 82.11 % = exactly 78. So the comparison to their figure is valid, but one
   sample is worth 1.05 points: **differences under ~5 points in that column are
   noise.** The ~19-point gap to Compact is ~18 samples and is real.
4. **We did not tune to beat their SVO number and we do not.** We trail Compact
   by roughly 9 points. A sweep over learning rate, triplet weight, batch size,
   cp_rank and node tying moved us ~3 points and ruled out both capacity and the
   triplet term as the constraint.
5. **Our reproduction lands 3–4 points below their published figures**
   (80.53 vs 83.55; 89.68 vs 93.68). The user accepted this as close enough.
   Per the user's instruction, **the reproduction figures are not published** —
   only DisCoCLIP's own published figures appear in the paper. The reproduction
   row above is internal evidence that our protocol matches theirs.

---

## 3. Do not use these figures

They appear in the chronological logs and are wrong or withdrawn.

| figure | where it came from | why it is void |
|---|---|---|
| SVO **91.71** | our own `row`-mode split | train/test image overlap 85.9 % vs the reference's 39.6 %. Leakage. |
| SVO **71.23** (grammar) | Wave B | checkpoint collision. **Replaced by 73.94 +/- 0.23** (§1b) |
| SVO **56.64** (CLIP text) | Wave B | same collision. **Replaced by 56.31 +/- 0.80** (§1b), which reproduces it |
| any SVO test/swap number from jobs 7498302–03, 05–07, 13–18 | the sweep | same collision. **Validation numbers from these jobs are fine** — per-epoch validation is computed in memory, so model selection over the sweep still stands |
| any SVO number from jobs 7499808–13, 7500246–54 | relaunch | these executed the ARO script, not the SVO one (my file-sync error); their logs show ARO metrics under SVO job names |
| "alignment head worth +12.7" | earlier exploration | an artefact of lr 0.003 |
| frozen-both-towers results | earlier exploration | discarded by the user's decision: training an alignment head defeats the point |

Two root causes behind most of the above, both now fixed:

- `svo/run.py` named its checkpoint directory from a second-resolution
  timestamp only, so jobs dispatched together as a batch shared one
  `best_model.pt`. Fixed by appending the scheduler job id. **ARO was never
  affected** — it already included a PID.
- I staged two files named `run.py` through one scratch path and overwrote the
  cluster's SVO script with the ARO one. Guards now verify script identity by
  content (`EXPERIMENT_NAME = "svo_probes"` present, `FINAL RESULTS` absent).

Standing rules: resolve checkpoints by **job id**, never by job name; never
stage same-named files through one scratch path.

---

## 4. What is still pending

18 jobs on the cluster. Nothing here changes the ARO or MNIST story; it all
lands in the SVO column and in the mirror row.

| jobs | what it produces | fills which cell |
|---|---|---|
| 7500275, 80, 85 | our model on their SVO data, 3 seeds | replaces the withdrawn 71.23 |
| 7500276, 81, 86 | TTN + CLIP text on SVO, 3 seeds | **2 of 3 in: 56.31 / 50.52** |
| 7500277–78, 82–83, 87–88 | finalist configs, 3 seeds | **DONE for batch 64: 73.94 / 80.35** (§1b); batch 128 at 2 of 3 |
| 7500279, 84, 89 | finalist config on the augmented training set | 2 of 3 in: 75.02 +/- 2.03, swap worse. Open |
| 7498326–27 | augmented data at word-freq threshold 10 | same question at 2× data |
| 7500274 | ARO seed 42, rerun after an OOM kill | confirms or revises the 77.63 / 60.41 |

**Write the SVO column as provisional.** The shape of the story will not change
— we lose on SVO by roughly 9 points — but the exact figure will move by a
point or two.

### A defect I reported here earlier, now withdrawn
I previously recorded that the CLIP-text arm's SVO-Swap evaluation fails with
`KeyError: 'true_processed_text'` because the swap parquet lacked that column.
**That was wrong.** `svo_swap_eval_e1_refdata.parquet` does carry
`true_processed_text` and `false_processed_text` (verified directly), and the
Wave B mirror arm produced a swap number (45.26) through this same path. The
traceback came from one of the misrouted jobs that executed the ARO script
against SVO environment variables. No fix is needed and nothing is blocked.

---

## 4b. Word-frequency threshold curve (7500349-54)

The question: does giving the model all the SVO data we have help, and where
does the word-frequency filter's optimum sit?

### A data bug was found and fixed first
`enrich_atoms` drops 8,407 of 26,189 atoms as "CCG compilation failures", but
**4,889 of those were compiled successfully in the past** and their diagrams are
still stored in the older `svo_*_probes_thresh*.parquet` files. The LMDB has
lost entries it once held. This surfaced because the rebuilt `thresh150` pool
matched its on-disk file exactly (4,659 = 4,659, zero missing ids) while
`thresh50` did not (9,107 rebuilt vs 15,199 on disk, 4,889 ids absent).

`build_augmented_train.py` now recovers those rows from disk
(`SVO_AUG_RECOVER_LOST`, on by default), restoring the pool to **22,671** rows
without re-running CCG compilation. 3,518 atoms remain genuinely uncompiled.

Any threshold dataset built before this fix understates its row count by ~25%.
The `_aug*` datasets are pre-fix; the `_r*` datasets are post-fix. **Use `_r*`.**

### The datasets (post-fix, all audited)

| threshold | pool | extras kept | train rows | vs theirs |
|---|---|---|---|---|
| reference (theirs) | — | — | 5,286 | — |
| 150 | 8,568 | 574 | 5,860 | +11% |
| 100 | 11,064 | 1,341 | 6,627 | +25% |
| 50 | 14,707 | 3,462 | 8,748 | +65% |
| 25 | 16,581 | 4,753 | 10,039 | +90% |
| 10 | 19,173 | 6,721 | 12,007 | +127% |
| 2 (all we have) | 22,444 | 9,326 | 14,612 | +176% |

Every dataset is a strict superset of the reference's 5,286 rows, with their
val/test/swap parquets copied byte-identical and test-image overlap re-measured
at **51.6% before and after augmentation in all six** -- the added rows make no
new contact with test.

### Why this might not work, and the early sign that it does
Each word in the DisCoCat tower owns a tensor trained only on sentences
containing that word, so a looser threshold adds rare words faster than it adds
rows and data-per-parameter falls: the reference data has 167 word tensors at
31.7 rows per symbol; `_aug50` has 453 at 15.6; `_aug10` has 1,284 at 8.3.

**I predicted on that basis that no threshold would beat the reference data.
The early validation numbers contradict me:** `g3_aug50` (augmented) leads at
0.7618 and 0.7545 against the reference-data control's 0.7585 and 0.7423. The
earlier pass that showed no gain was confounded -- it ran at
`triplet_weight 40000`, which costs ~3 points. Treat the prediction as open
until the curve lands.

**Do not quote** the pre-fix `_aug*` results at `triplet_weight 40000`
(test 0.7235 / 0.7262 / 0.7029 / 0.7348): wrong optimisation setting and a
depleted pool.

---

## 5. The claim the results support

Two-sided, and both sides measured on DisCoCLIP's own data and splits:

1. **A structured text tower carries compositional benchmarks outright.** We
   beat Compact on ARO by +7.6 attribution / +4.6 relation with **zero
   pretrained vision parameters**, and pass BLIP on relation. Swapping only the
   text tower for CLIP's collapses this to below chance (46.55 / 47.89) — a
   ~30-point swing that isolates the grammar tower as the cause.
2. **A from-scratch structured vision tower is data-bound, not broken.** It
   reaches 98.88 % on MNIST with near-orthogonal embeddings where frozen CLIP
   manages 89.01 % at cosine 0.9352, and it is genuinely grounded on SVO
   (caption swap: 72.08 → 51.95). But at 5,286 training rows it trails frozen
   CLIP on SVO by ~9 points.

The asymmetry is the finding. Structure buys compositional generalisation on
the language side immediately; on the vision side it buys a well-conditioned
representation that still needs data to compete.

### Dataset note, if the augmented runs are used
See **§4b** for the datasets, the leakage audit, and the LMDB recovery fix.
Pre-fix `_aug*` row counts that appear in `docs/logs/coling_run_log.md` understate the
pool by ~25%; the `_r*` datasets are the correct ones.

---

## 6. Is the current model the same as the one that gave 91.71?

**Architecture: yes, identical.** Same TTN image tower (B1 feature map, cp_rank
128), same DisCoCat text tower, `bond_dim 10`, `embedding_dim 512`, no
alignment head, no non-linear contractions. Verified by diffing the configs of
job 7437391 (the 0.9171 run) and job 7500277 (the current 73.94 run).

**Hyperparameters: three differences.**

| | old (91.71) | current (73.94) |
|---|---|---|
| dataset | `_thresh150_lemmafix_rowsplit` | `_e1_refdata` |
| **triplet_weight** | **100.0** | **0.0** |
| image_lr | 5e-5 | 3e-4 |
| batch_size | 128 | 64 |
| n_symbols | 260 | 167 |
| text_model_params | 3.1M | 1.66M |

text_lr, both weight decays, temperature, triplet_margin, max_epochs and
patience are identical.

Two corrections to things stated earlier in this campaign:

1. **The SVO improvement sweep never tested `triplet_weight 100`.** It swept
   `{0, 40000}`, and the config treated throughout as "our known-good baseline"
   used 40000. The run that actually produced 91.71 used 100 -- bracketed but
   never covered.
2. **The vocabularies differ** (260 vs 167 symbols, so 3.1M vs 1.66M text
   parameters). That follows from the dataset, not from an architecture choice,
   but the old model did carry ~1.9x the trainable text capacity.

### Why 91.71 is still withdrawn
The split's train/test positive-image overlap is **83.9%**, measured, against
**51.6%** for DisCoCLIP's own split (and 0.0% for our strict `grouped` split).
Training volume was nearly identical (5,495 vs 5,286 rows), so the gap cannot
be attributed to data quantity.

The swap column corroborates it: on that split our SVO-Swap was 0.8889,
**below** DisCoCLIP's 0.9368 -- the only cell where the old table lost.
SVO-Swap is caption-side (one image, two captions), so image leakage cannot
help it. A leaky split inflating the image-side number while leaving the
caption-side number below theirs is the signature of image leakage, not of a
better model.

### ANSWERED (2026-10-09): it was the split, measured not inferred
`oldcfg` ran the 0.9171 run's **exact hyperparameters** (image_lr 5e-5,
triplet_weight 100, batch 128) on DisCoCLIP's data, 3 seeds:

| arm | data | overall |
|---|---|---|
| the 91.71 config, on their data | theirs | **72.71 +/- 1.84** |
| current best config, on their data | theirs | 73.94 +/- 0.23 |
| the 91.71 config, on the leaky split | 83.9% overlap | 91.71 |

The old configuration is **slightly worse** than the current one on honest
data. So the entire ~18-point difference is attributable to the split, and the
`91.71 was leakage` verdict is now isolated rather than inferred. `triplet_weight
100` was also tested in its own right at the best lr/batch: **72.46 +/- 0.42**,
below triplet 0. The sweep's gap is closed and its conclusion is unchanged.

### Superseded: the test that was running
Config differences within the explored range move results by ~1-3 points
(triplet 40000 -> ~73, triplet 0 -> 73.94), while the overlap difference is 32
points of leaked test images. But that is inference, not measurement. Two arms,
3 seeds each:

| arm | config | reads |
|---|---|---|
| `oldcfg` | the old run's exact hyperparameters on THEIR data | lands near 74 -> the 18 points were the split; near 85 -> it was the config |
| `tw100` | `triplet_weight 100` at the sweep's best lr/batch | fills the gap the sweep left |

Until these land, "91.71 was leakage" is **well-evidenced but not yet
isolated**. Do not put a number on how much of it was leakage.

---

## 7. Small trainable transformer controls (2026-12-28, local runs on Apple M3 Pro, MPS)

CLIP-architecture transformers, random init, trained from scratch, parameter-matched per tower.
Test hard-negative accuracy, **single run, seed 42**, patience 10, max 100 epochs, best epoch by validation.
Text lr 1e-3 only. No learning-rate sweep (author's decision, 2026-12-29).

| image / text | ARO attr | ARO rel | ARO all | SVO | subj | verb | obj | SVO-Swap | val (ARO, SVO) | best epoch (ARO, SVO) |
|---|---|---|---|---|---|---|---|---|---|---|
| TTN / small text | 72.80 | 58.90 | 66.53 | 73.27 | 66.82 | 69.99 | 84.16 | 71.58 | 66.08, 74.26 | 85, 48 |
| small image / grammar text | 79.86 | 59.67 | 70.75 | 73.05 | 69.61 | 70.32 | 80.53 | 72.63 | 70.20, 76.32 | 38, 27 |
| small image / small text | 71.83 | 58.90 | 66.00 | 70.62 | 66.59 | 66.52 | 80.92 | 65.26 | 66.07, 71.64 | 35, 21 |

**Parameters.** Small text: ARO 15,958,784 (4 layers, width 256, 8 heads); SVO 1,650,784 (4 layers, width 32,
2 heads). The token embedding is 12.6M / 1.58M of these. Small image: 7,128,960 (10 layers, width 240, 8 heads,
8px patches, 64 tokens; TTN 7,103,126 with 256 leaves). 4px patches ran out of memory at batch 128.

**Settings.** As the paper's runs. ARO: batch 128, image lr 5e-5, triplet 40,000, linear contractions,
alignment head on, data `aro_*_raw.parquet` (existing rows plus the atlas captions joined on `sample_id`,
not lemmatised). SVO: batch 64, image lr 3e-4, triplet 0, no head, `_e1_refdata` rebuilt locally
(5,286 / 1,849 / 1,848 rows, 95 swap, 167 symbols, 1,656,832 grammar parameters, all matching the cluster).

**Caveats.** Image embeddings on ARO have collapsed (mean pairwise cosine 0.999 to 1.0); no blank-image
test has been run on these checkpoints. Winoground and SugarCREPE were not evaluated (files absent).

**Logs and launch scripts:** `runs/logs/small_clip/`. **Checkpoints:** under `runs/checkpoints/`;
each log prints its path.

### 7b. Audit of the SVO and ARO numbers (2026-12-29) — read before quoting section 7 or 74.30

`runs/logs/small_clip/audit.sh` on the local checkpoints; its "all" figure reproduces each log exactly.

**SVO: DisCoCLIP's released split shares content between train and test.** 728 of 1,848 test rows (39%) have
their (caption, positive image) pair in training. 51.6% of distinct test positive images are training positives.

| SVO test subset | n | TTN / small text | small image / grammar | small image / small text |
|---|---|---|---|---|
| all | 1,848 | 73.27 | 73.05 | 70.62 |
| (caption, positive image) in train | 728 | 96.70 | 100.00 | 95.33 |
| that pair not in train | 1,120 | 58.04 | 55.54 | 54.55 |
| neither image anywhere in train | 382 | 62.83 | 57.59 | 60.99 |

A text-blind rule, "prefer the image that was a training positive", scores 55.65%.
So the from-scratch SVO figures are largely recall of training pairs. The split is the same for every model
we train and for DisCoCLIP. Our TTN / grammar checkpoints of record are on the cluster and are not yet stratified.

**74.30 / 85.26 is not like for like with section 7.** It is `n_k3_w0` (section 1i): each training row repeated 4x.
The new runs use each row once. Compare with the plain configuration: 73.94 +/- 0.23 / 80.35 +/- 4.97
(seed 42: 73.76 / 74.74).

**ARO:** no image is shared between train and test. 24% of test true captions occur as training true captions
(a property of the benchmark, same for every model). Blank-image test: TTN / small text 66.54 vs 66.56
(same decision on 100.0% of rows); small image / grammar 70.75 vs 70.72 (99.5%); small image / small text
66.01 vs 65.99 (100.0%). The image is unused.
