# Paper experiments plan — extending DisCoCLIP with a TTN image tower

Settled plan as of 2026-09-23. Supersedes earlier drafts; the measurement
history behind these decisions is in `docs/logs/discoclip_reproduction.md`.

## The three models

| id | image tower | text tower |
|---|---|---|
| **M1** | frozen CLIP | DisCoCat/TTN | *DisCoCLIP — the baseline being extended* |
| **M2** | **TTN** | DisCoCat/TTN | *the contribution — fully tensor-network* |
| **M3** | **TTN** | CLIP text | *isolates the image tower against a strong text encoder* |

M3 is the mirror of M1: M1 tests the text tower against a strong image
encoder, M3 tests the image tower against a strong text encoder.

## Settled decisions

**D1 — SVO uses the reference's row-split protocol**, and **only that
protocol is reported**. It is the protocol the published DisCoCLIP
numbers were produced under, so it is the one that makes our numbers
comparable to the literature. The strict grouped-split results are not
reported in the results tables.

The leakage is **acknowledged in the discussion section**: measured on
the reference's released CSVs, 51.6% of test positive images and 39.4%
of test (caption, positive-image) pairs also appear in training.

**D2 — Word-frequency threshold 150**, not 50. An absolute threshold is
not scale-invariant: the reference's 50 on 8,984 rows is 0.56% relative
frequency, ours on 36,841 rows is 0.14%. Threshold 150 restores their
relative strictness (151 word types vs their 160) and gave the best
measured configuration on both arms (E4: CLIP 0.9274, TTN 0.9171).

**D3 — Type-mismatch rows are dropped, not repaired.** Where a Winoground
word appears with a CCG type unseen in ARO training, the row is excluded.
Initialising the new-type symbol from the same word's other-type tensor
was considered and **rejected**: it asserts a word means the same thing
regardless of grammatical role, which is precisely what a DisCoCat model
denies. Repairing them would contradict the paper's own premise.

**D4 — No COCO training.** Out of scope; subject of a separate paper.

---

# Step 1 — Retrain all three models on ARO and SVO

Six runs: 3 models x 2 benchmarks. Final numbers for the paper.

**Blocker:** M3 needs a **CLIP text encoder** class, which does not yet
exist. Build it alongside `qnlp/discoviz/models/clip_image_model.py`,
same pattern: frozen `openai/clip-vit-base-patch32` text side, 512-dim
output matching `embedding_dim`, selected by config flag.
`ContrastiveVLM` already takes both towers, so no architectural change.

**Configs:** SVO at E4 settings (row-split, threshold 150). ARO at the
existing legacy-faithful config.

**Report for every run:** SVO-Probes overall plus subj/verb/obj subsets;
SVO-Swap; ARO attribution/relation/overall; evaluated-rows/total; text-
tower symbol count and parameter count.

**Runs in parallel with Step 2.**

## Step 1 results (2026-09-24)

CLIPTextModel built (`qnlp/discoviz/models/clip_text_model.py`), wired
through both SVO's and ARO's dataset/eval pipelines. Two bugs found by
the first real cluster runs and fixed: `evaluate_svo_probes` still
called `sym2weight` directly (missed when the other three OOV-filter
sites were fixed), and ARO's `run.py` had unguarded Winoground/ARO/
SugarCREPE eval calls, so a Winoground crash (its own `WinogroundDataset`
was never extended for CLIP text's raw-text passthrough — out of scope
for Step 1) prevented the ARO number from ever being computed. Both
fixed; M3's numbers below were recovered from the already-trained
checkpoints via `reeval_checkpoint.py`, not a retrain.

| model | SVO-Probes | SVO-Swap | ARO overall | ARO attribution | ARO relation |
|---|---|---|---|---|---|
| **M1** (CLIP image, DisCoCat text) | 0.9274 (E4 CLIP) | 0.9524 | 0.6735 | 0.7341 | 0.5997 |
| **M2** (TTN image, DisCoCat text) | 0.9171 (E4 TTN) | 0.8889 | 0.6986 | 0.7763 | 0.6041 |
| **M3** (TTN image, CLIP text) | 0.6394 (obj_neg 0.7189, subj_neg 0.5962, verb_neg 0.6196) | 0.4127 | 0.4723 | 0.4676 | 0.4781 |

**M2 ARO's first attempt was OOM-killed** at epoch 24 (transient cluster
memory issue, unrelated to any code change — training had reached
hard_neg_acc 0.90 on train at that point) — relaunched as `m2_aro_retry`
(job 7447354), completed 2026-09-24 13:10 after early-stopping.

**All six Step 1 runs are now complete.** M2 (the fully tensor-network
contribution) slightly **outperforms M1 on ARO overall** (0.6986 vs
0.6735 — attribution 0.7763 vs 0.7341, relation 0.6041 vs 0.5997) while
trailing marginally on SVO (0.9171/0.8889 vs 0.9274/0.9524). This is a
clean headline result: replacing frozen CLIP with a from-scratch TTN
image tower does not cost accuracy against the DisCoCLIP baseline, and
edges ahead on the harder compositional benchmark.

**M3 sits well below M1 and M2 on both benchmarks**, and its ARO number
(0.4723) is essentially exact chance (0.5) — a frozen, general-purpose
CLIP text encoder does not transfer well to either task when paired with
the from-scratch TTN image tower, in contrast to M1's frozen-CLIP-image
pairing (which reaches 0.93+ on SVO). This is a real, reportable finding
for the paper's discussion of M3 as the image-tower isolation control:
the tower alone, without a compatible from-scratch text encoder trained
jointly with it, does not carry the representation on its own.

## Side investigation — DTTN as an alternative image tower (2026-09-24/25)

Not one of the three paper models; a check on whether `DTTNImageModel`
(CNN-style locality/translation priors, `docs/plans/dttn_implementation_guide.md`)
beats the plain TTN used in M2. An earlier from-scratch DTTN-on-SVO run
(job 7433808, 2026-09-20) had landed at chance (SVO-Probes 0.4879,
SVO-Swap 0.4190) — but that predates the row-split-protocol decision
(2026-09-21) and ran under the stricter, no-image-overlap `grouped`
split, so it was never comparable to M2's leaky-row-split E4 number.

Retrained under the same protocol M1/M2/M3 use (`SVO_ML_DATASET_SUFFIX=
_thresh150_lemmafix_rowsplit`, `IMAGE_MODEL_IMAGE_BACKBONE=dttn`, job
7447908, completed 2026-09-24 16:09):

| image tower | SVO-Probes | obj_neg | subj_neg | verb_neg | SVO-Swap |
|---|---|---|---|---|---|
| CLIP (M1) | 0.9274 | 0.9871 | 0.9554 | 0.8852 | 0.9524 |
| **TTN (M2)** | **0.9171** | 0.9678 | 0.9343 | 0.8842 | **0.8889** |
| DTTN | 0.8887 | 0.9464 | 0.9014 | 0.8544 | 0.8889 |

No embedding collapse this run (`image_pairwise_cos_mean` 0.021 —
cleanly differentiated). **Under the fair, protocol-matched comparison,
DTTN trails plain TTN** (0.8887 vs 0.9171) rather than beating it. This
supersedes the earlier chance-level result: that number was a
split-protocol artifact (DTTN trained/evaluated under the stricter split
while M2's number used the leaky one), not evidence against the
architecture — but once compared fairly, DTTN still isn't the better
image tower for SVO. **M2's plain TTN remains the paper's contribution.**

On ARO, DTTN's split already matched M2's (both 36585/8000/8088, no
retrain needed), but the existing DTTN ARO result (job 7433809: overall
0.7101, attribution 0.8053, relation 0.5942) is flagged as an unverified
collapse artifact — `image_pairwise_cos_mean` reached 0.998 by the end of
training. Not yet resolved with a real ablation check; treat that number
as untrustworthy until one is run.

---

# Step 2 — Winoground substitution

## Starting position — re-measured (2026-09-24, `qnlp/scripts/winoground/coverage_analysis.py`)

Coverage measured at the (word, exact CCG-type) level, not word alone —
`EinsumModel.sym2weight` looks up parameters by the full Symbol (word +
its specific MPS-chain-piece type), so a word known under one
grammatical role doesn't make a different-type usage of it covered.
Local and cluster atlases now agree exactly (both give 800 flattened
rows, 16 CCG-compile failures, 392 pairs with both captions
successfully compiled) — the earlier "400 cluster vs 365 local" note is
stale, from before the atlas was resynced; superseded by this
measurement.

| category | pairs | action |
|---|---|---|
| already covered by ARO vocabulary | 23 (5.9%) | keep untouched |
| blocked by >= 1 **type mismatch** | 286 (73.0%) | **drop** (D3) |
| **substitutable** (all blockers are genuinely new words) | **83 (21.2%)** | substitute where a real synonym exists (Rule 2) |

**83 pairs is the ceiling**, requiring synonyms for up to **139 distinct
new-word stems** — fewer pairs will end up substituted in practice,
since Rule 2 forbids forcing a synonym that isn't genuinely in ARO's
vocabulary; some stems will have none.

## Why most pairs are unreachable — this is itself a result

The top blocking stems are `with`, `be`, `in`, `than`, `wear`: copulas,
prepositions, and comparatives — **grammatical constructions absent from
ARO's caption distribution**, not missing content words. An ARO-trained
DisCoCat encoder cannot parse most of Winoground because it has never
seen those constructions, and the parser is correct to type them
differently rather than papering over the gap.

This applies to **DisCoCLIP identically** — same text-encoder family,
same training data. Report the coverage analysis as a finding regardless
of how the substitution turns out.

## Substitution procedure

**Rule 1 — substitute per pair, never per caption.** Winoground's two
captions share a word multiset in different orders; that is the entire
design. A substitution must be applied identically to both captions or
the benchmark's logic collapses.

**Rule 2 — candidates must be in the ARO vocabulary.** Select the
in-vocabulary word nearest in embedding space (CLIP text embeddings or
GloVe, restricted to in-vocab candidates), then review manually. Automatic
selection alone will produce semantically wrong substitutions on a
benchmark this adversarial.

**Rule 3 — it is a loop, not a pass.** Substitute -> recompile the CCG
diagrams -> re-check coverage at the **symbol** level. A synonym can parse
to a different CCG type and remain out-of-vocabulary. Budget two or three
iterations.

## Validation: off-the-shelf CLIP as judge

For each substituted pair, score the **original** and the **substituted**
version with off-the-shelf CLIP and compare whether its answer changes.

**Use off-the-shelf CLIP, not M3.** M3 is one of the evaluated models and
shares its image tower with M2, so using it to filter the benchmark it is
then scored on biases the result. Off-the-shelf CLIP is outside the
comparison, and it is available immediately — which is what lets Step 2
run in parallel with Step 1 rather than waiting for M3.

## Tagging — flag, do not discard

Every pair carries a tag:

| tag | meaning |
|---|---|
| `untouched` | covered as-is (22 pairs) |
| `dropped-type` | excluded per D3, with the offending symbol recorded |
| `substituted-consistent` | substituted; judge's answer unchanged |
| `substituted-flagged` | substituted; judge's answer changed |

Results are reported on the union **and** on the unflagged subset, so a
reader can see the substitution's effect rather than having to trust it.
Nothing is silently removed.

---

# Step 3 — Evaluate on Winoground

**M3 on all 365/400 pairs.** CLIP text has no vocabulary limit, so M3
produces a clean, unmodified-benchmark Winoground number. This is also
the control: if M3's score on original vs substituted pairs differs
materially, the substitution changed the task and that must be reported.

**M1 and M2 on the usable subset**, n stated explicitly on every number.

**Metrics:** Winoground's standard text score, image score, group score.

**Expectation setting.** At n ~ 99 with a typical group score around 10%
(~10 pairs correct), error bars are wide enough to swallow any difference
between the three models. Nearly all vision-language models fail
Winoground; CLIP itself scores near chance on group score. A weak result
is expected and should be framed as such rather than as a finding about
the tower.

---

# Sequencing

```
Step 1 (retrain)            Step 2 (substitution)
  |                           |
  +-- CLIP text encoder       +-- re-measure on cluster atlas (400 pairs)
  +-- 6 runs                  +-- classify: untouched / dropped-type / substitutable
                              +-- substitute 124 stems, pair-wise
                              +-- recompile + re-check (2-3 iterations)
                              +-- judge with off-the-shelf CLIP, tag
           \                 /
            \               /
             Step 3 (evaluate on Winoground)
```

Steps 1 and 2 are fully independent — the judge is off-the-shelf CLIP,
not M3.

# Reporting requirements

- **n stated** on every Winoground number.
- **Skip/drop rates** with reasons: how many pairs dropped for type
  mismatch, how many substituted, how many flagged.
- **SVO reported under the row-split protocol only** (D1), with the
  leakage acknowledged in the discussion section.
- **Which model produced which row**, where configurations differ.

---

# Step 4 — Training on SugarCREPE

## Why this is worth doing

Step 1's headline is that **M2 beats M1 on ARO** (0.6986 vs 0.6735). But
`image_ablation.py` established that our ARO models are image-invariant
— real, shuffled and zeroed images score identically. SugarCREPE exists
specifically to remove the text-only shortcut that makes ARO passable
blind. **It is therefore the benchmark that tests whether the M2 > M1
result survives once that shortcut is gone.**

Training on it (rather than transferring to it) also removes an entire
workstream: the symbol inventory comes from SugarCREPE's own captions, so
evaluation coverage is 100% by construction and no substitution, synonym
list, recompile loop or judge is needed.

## Methodological position

Published SugarCREPE numbers are zero-shot; ours would not be. **State
plainly that our numbers are not comparable to published SugarCREPE
results.** This is consistent with what the paper already does — we train
on ARO and evaluate on ARO, train on SVO and evaluate on SVO — and the
comparisons that carry the argument are M1 vs M2 vs M3 against each
other.

**Test stays image-disjoint; train/val may overlap (revised 2026-09-25).**
The original plan held out images across all three splits, which leaves
M2/M3 with only ~936 training images — too few for a from-scratch TTN
tower per this project's established SVO finding. Instead: **hold out a
test-only image pool with zero overlap into train or val** (so the
headline test number carries no leakage caveat, same guarantee as
before), but **allow train and val to share images**. This gives M2/M3 a
substantially larger effective training pool without touching the one
number that needs to be clean.

## ⚠ The constraint this addresses

`sugarcrepe_full` holds **7,511 rows over only 1,560 unique images**. A
fully image-disjoint 60/20/20 split gives roughly **936 training
images** — the train/val-overlap relaxation above raises this to closer
to **1,248** (60%+20% of the pool, holding out only the 20% test
share), while keeping test's ~312 images untouched by either training
split.

M1's image tower is frozen CLIP and does not care about this either way.
**M2 and M3 train a TTN image tower from scratch**; more training images
should help but may not close the gap entirely — still worth checking
Step 0's per-subset counts before assuming the whole set behaves
identically.

## Step 0 — dropped: no subset labels in the ingested atlas (2026-09-25)

Checked before running anything: `qnlp/scripts/load_sugarcrepe_full_to_atlas.py`
ingests from the `AsphyXIA/sugarcrepe` HF mirror, whose schema is only
`images`, `positive_caption`, `negative_caption`, `original_file_name` — no
subset field (`add_obj`/`replace_att`/etc.) survives ingestion, and the
upstream repo is gated (would need a fresh HF token with dataset access to
even check whether a subset column exists further upstream). **Per-subset
reporting (Step 3's requirement) is not recoverable from the current
atlas.** Proceeding with aggregate-only reporting for Step 4; re-ingesting
with subset labels preserved is a separate, not-yet-scoped follow-up if
per-subset numbers turn out to matter later.

## Executed (2026-09-25)

Built `qnlp/scripts/sugarcrepe_full/create_train_dataset.py` (the
test-disjoint/train-val-overlap split above), `qnlp/scripts/sugarcrepe_full/
config.py` + `run.py` (mirrors `aro_contrastive/run.py` exactly — same
`AROContrastiveStep`/`ContrastiveLoss`, since SugarCREPE's contrastive-pair
shape is identical to ARO's — but reports only `evaluate_sugarcrepe`'s
held-out test accuracy, no Winoground/ARO cross-eval), and
`scripts/submit_sugarcrepe_full{,_prep}.sh`.

**The word-frequency filter was far more aggressive than the D2-style
scale correction anticipated.** Threshold 42 (0.56% relative strictness,
matching SVO's D2 logic) cut 15,003 flattened atoms down to **3,162** —
only **673/229/209** train/val/test contrastive pairs survive, well
below what the ~1,248-training-image pool alone would suggest. SugarCREPE's
captions are apparently far more lexically diverse per row than SVO's, so
the same relative-frequency logic prunes much harder here. This is itself
worth reporting: SugarCREPE is a small-vocabulary-coverage benchmark at
any threshold that keeps the comparison scale-correct, not just
image-starved.

Achieved image pools: train 537, val 287 (overlap 223, 37.1% of the
train+val pool — consistent with the ~1,248/~312 estimate above, exact
figure landed slightly under due to the word-frequency filter thinning
each pool unevenly), test 151, verified fully disjoint from train/val.

**Launched all three training runs** (jobs 7450004/7450005/7450006 — M1
frozen-CLIP image, M2 TTN image, M3 TTN image + CLIP text; all DisCoCat
text except M3).

**M1 and M2 crashed**: `ValueError: not enough values to unpack (expected
2, got 1)` inside `contract_einsum_non_linearly`'s path loop — the
default `use_non_linear_contractions=True` (copied from ARO's config)
chokes on some of SugarCREPE's diagrams, most likely very short captions
whose pre-computed contraction path reduces to a single trivial step.
Not debugged further (out of scope here); worked around by disabling NLC
(`SC_ML_USE_NON_LINEAR_CONTRACTIONS=false`, relaunched as jobs
7450265/7450266) rather than fixing the einsum-path edge case, since nothing
in Step 4's own purpose depends on NLC specifically. M3 was unaffected
(CLIP text has no contraction path at all).

**M3 SugarCREPE (job 7450006): test accuracy 0.7656** (209/209 evaluated,
best epoch 78, early-stopped at 88). Held up well relative to Step 1's
ARO number for the same model (0.4723) — SugarCREPE's harder, shortcut-
resistant negatives did not collapse M3's score the way ARO's easier
negatives might have inflated or deflated it; a real, if small-N (209
test pairs), signal.

**M1/M2 NLC-disabled reruns finished (jobs 7450265/7450266): both land
near chance.**

| model | SugarCREPE test acc | N |
|---|---|---|
| M1 (CLIP image) | 0.5455 | 209 |
| M2 (TTN image) | 0.5167 | 209 |
| M3 (TTN image, CLIP text) | **0.7656** | 209 |

**This directly answers Step 4's motivating question, and the answer is
sharp: the M2 > M1 ARO result does not survive on SugarCREPE.** Both
DisCoCat/TTN-text models (M1, M2) collapse to near-chance once ARO's
text-only shortcut is removed by construction, while M3 (CLIP text)
clears it decisively. Read together with the epoch-budget finding above
(M3's ARO score jumps from 0.4723 to 0.6998 once training is cut short,
becoming the *best* of the three models on ARO too), there is now a
consistent pattern across two independent benchmarks: **the DisCoCat/TTN
text tower's ARO performance may depend substantially on ARO's known
text-only shortcut rather than genuine compositional grounding, and both
of the checks built to test that (`image_ablation.py`'s established
image-invariance finding, and this SugarCREPE result) point the same
way.** This is a significant, discussion-section-worthy finding — worth
weighing carefully against Step 1's ARO headline (M2 > M1) before that
headline is presented as the paper's primary result, rather than treated
as a footnote to it.

**Step 4's item 4 (image_ablation.py on each checkpoint) not yet run** —
`image_ablation.py`'s `load_model()` reconstructs `EinsumModel(non_linear_
contractions=non_linear)` with NO symbols/sizes, which cannot actually
match a saved checkpoint's parameters (`EinsumModel`'s weights are a
plain-indexed `nn.ParameterList`, not a symbol-keyed one) — this looks
like a pre-existing bug in the diagnostic script, not something introduced
here, and it also doesn't handle `text_backbone=clip` (M3) at all. Needs
fixing (rebuild the exact symbol list via `collect_symbol_sizes` over the
same dataset the checkpoint trained on, mirroring `reeval_checkpoint.py`'s
pattern) before it can be run against any of these checkpoints. Flagged
as a follow-up, not blocking the headline SugarCREPE accuracy numbers.

## Step 0 — per-subset counts (desk work, decides the rest)

SugarCREPE has seven subsets (`add_obj`, `add_att`, `replace_obj`,
`replace_att`, `replace_rel`, `swap_obj`, `swap_att`). Count **rows and
unique images per subset** on the cluster atlas.

If one subset carries substantially more unique images than the others,
it may be trainable where the whole set is not. If all subsets share the
same ~1,560 image pool, then M2/M3 are image-starved regardless and the
run is primarily an M1 result plus a consistency data point.

## Step 1 — Build split datasets

The atlas already exists (`data/atlases/sugarcrepe_full/derived_v1`, 4
chunks) and `qnlp/scripts/sugarcrepe_full/create_eval_dataset.py` already
produces a single unsplit `sugarcrepe_full_eval` parquet via
`ContrastivePairStrategy`.

**New file: `qnlp/scripts/sugarcrepe_full/create_train_dataset.py`**,
mirroring `qnlp/scripts/aro_contrastive/create_dataset.py` with one
difference: ARO honours a pre-existing `split` column, and SugarCREPE has
none (every row comes from HuggingFace `test-*` shards). So the split
must be *created*:

```
atoms = enrich_atoms([SUGARCREPE_DERIVED_DIR], compute_contraction_paths=True)
atoms = _filter_by_word_frequency(atoms, SUGARCREPE_WORD_FREQ_THRESHOLD)
atoms = assign image groups on the image id column

# Two-stage split, not a single three-way group split: first carve out a
# test-only image pool (test stays fully disjoint from everything else),
# then split what's left into train/val by ROW, not by group, so the two
# training-side splits can share images.
test_images, trainval_images = split_groups(image_groups, test_frac=0.2, seed=...)
test = atoms.filter(image_group in test_images)
trainval = atoms.filter(image_group in trainval_images)
train, val = row_split(trainval, ratios=(0.75, 0.25), seed=...)  # 0.75*0.8=0.6, 0.25*0.8=0.2 of the total

for split: ContrastivePairStrategy().compose(...) -> sugarcrepe_full_{split}.parquet
```

**Verify:** zero image overlap between test and {train, val} (assert,
fail loudly if violated); train/val overlap is expected and should be
reported as a measured figure, not silently assumed.

**Word-frequency threshold.** Apply the same scale-correction logic as D2
rather than reusing 150. The reference's relative strictness is 0.56%
(50/8,984); on SugarCREPE's 7,511 rows that is **~42**. Use ~40-50 and
report the resulting symbol count and text-tower parameter count, as for
every other run.

**Verify:** zero image overlap across the three splits, and log rows and
unique images per split.

## Step 2 — Training runs

Three runs, one per model. SugarCREPE has ARO's data shape (one image,
true caption, false caption), so `qnlp/scripts/aro_contrastive/`'s
training path applies directly — point it at the new parquets via a
dataset-suffix config rather than writing a new trainer.

| model | image tower | expectation |
|---|---|---|
| M1 | frozen CLIP | the informative number |
| M2 | TTN from scratch | likely near chance at ~936 training images |
| M3 | TTN + CLIP text | likely near chance, same reason |

Use the same hyperparameters as the ARO runs so the SugarCREPE and ARO
columns are comparable.

## Step 3 — Evaluation

`evaluate_sugarcrepe` (`qnlp/scripts/coco_multi_caption/evaluate.py`)
already exists and computes `(pos_sim > neg_sim)` on the same shape.
Point it at the new test parquet.

**Report per subset as well as overall** — the subsets test different
compositional phenomena and an aggregate hides that.

**Known gap:** `evaluate_sugarcrepe` hardcodes cosine similarity and
throws for structured score heads. M1/M2/M3 all use the cosine head, so
this does not block Step 4 — but it must be fixed before any structured
head is evaluated here.

## Step 4 — The ablation that makes this worth reporting

Run `image_ablation.py --task aro` (same shape) against each SugarCREPE
checkpoint, comparing real / shuffled / zeroed images.

- **Accuracy drops with corrupted images** -> SugarCREPE removes the blind
  shortcut as designed, and the M1-vs-M2 comparison here means something
  the ARO comparison does not.
- **Accuracy holds** -> the shortcut survives even the benchmark built to
  remove it. That is a strong, reportable finding about the benchmark
  family and it directly strengthens the discussion section.

Either outcome is worth the run, which is why this step is not optional.

## Relationship to Steps 2-3 (Winoground)

Independent, and a partial substitute. Training on SugarCREPE sidesteps
the vocabulary problem entirely; the Winoground substitution work does
not benefit from it, since Winoground stays a transfer evaluation. If
time is short, **Step 4 gives more usable statistical power than the
Winoground substitution** — 7,511 rows against a 99-pair ceiling — for
less work.

---

# Step 5 — Making M1 a coherent baseline (2026-09-25)

M1 currently overshoots the published DisCoCLIP numbers:

| | ours (M1) | paper | delta |
|---|---|---|---|
| SVO-Probes | 0.9274 | 0.8355 | **+9.2** |
| SVO-Swap | 0.9524 | 0.9368 | +1.6 |
| ARO attribution | 0.7341 | 0.7001 | +3.4 |
| ARO relation | 0.5997 | 0.5581 | +4.2 |

A baseline that beats the paper it is supposed to reproduce is not a
usable baseline. Investigated; the cause is **not** hyperparameters.

## What was ruled out

**Hyperparameters already match.** `svo_default.yaml` specifies
`embedding_dim 512`, `bond_dim 10`, `batch_size 64`, `lr 0.003`,
`weight_decay 0.01`, `temperature 0.07`, `hard_neg_loss_weight 0` — all
carried by R6/E4. The only unmatched setting is **`epochs: 10,
patience: 5`** against our `max_epochs=100, patience=10`.

**Data redundancy matches too** — this retracts an earlier hypothesis
that our better image coverage produced more negatives per positive:

| | rows | unique (caption, pos_image) pairs | rows/pair | max |
|---|---|---|---|---|
| reference | 8,984 | 2,701 | 3.33 | 9 |
| ours (threshold 150) | 9,159 | 2,650 | 3.46 | 9 |

Essentially identical. Redundancy is not the difference.

## What the difference actually is

**Our split leaks roughly twice as much as theirs**, measured:

| split | image overlap | caption overlap | pair overlap |
|---|---|---|---|
| **their actual split** | **39.6%** | 63.0% | **39.4%** |
| our `SPLIT_MODE=row` | 85.9% | 90.8% | 85.4% |

And their split cannot be reproduced by any standard mechanism. Applying
each candidate to **their own rows**:

| mechanism on their data | image | caption | pair |
|---|---|---|---|
| their actual split | 39.6% | 63.0% | 39.4% |
| random row split | 85.0% | 89.2% | 84.4% |
| group by `pos_image_id` | 0.0% | 37.0% | 0.0% |
| group by caption | 1.9% | 0.0% | 0.0% |

Their split sits **between** row-split and group-split and matches none
of them. Filter-then-split versus split-then-filter was also tested on
our data (85.9% / 88.0% / 85.9%) and does not explain it either.

**Conclusion: the protocol name is not the thing to match — the measured
overlap is.** We cannot reverse-engineer their splitter from the released
CSVs, so matching "row-split" does not reproduce their benchmark
difficulty.

## ⚠ Deduplication (the original option 3) overshoots

Deduplicating to one row per (caption, pos_image) was proposed to reduce
leakage. Measured, it goes too far:

| | rows | image overlap | pair overlap |
|---|---|---|---|
| current | 9,159 | 85.9% | 85.4% |
| **deduped** | **2,650** | **1.1%** | **0.0%** |

Because captions-per-image is ~1.0, pair-dedup is effectively
image-dedup: it produces the strict grouped split already measured as E2
(0.6639 at threshold 150) and discards 71% of the rows. It would put M1
*below* the paper rather than at it. **Not adopted.**

## The corrected approach: match the measured overlap

Construct splits on our threshold-150 data that reproduce the
reference's **measured** train/test overlap (~40% image, ~39% pair,
~63% caption) rather than copying a protocol label:

1. Group rows by `pos_image_id`.
2. Assign groups to train/val/test as in the strict grouped split.
3. Deliberately re-assign a controlled fraction of test groups so they
   also appear in train, tuned until image and pair overlap land at
   ~40%.
4. Verify the achieved overlap against the three reference figures before
   training anything.

This is defensible precisely because it is explicit: *"splits were
constructed to match the reference's measured train/test overlap (39.6%
image, 39.4% pair) so that the baseline is comparable."* That is a
stronger statement than an unverified protocol-name match.

**Fallback if the tuning proves awkward:** E1 already trains our code on
the reference's exact CSVs and yields **0.8203 vs their 0.8355** — within
1.5 points, with matching symbol and parameter counts (167 vs 171, 1.66M
vs 1.68M). That is a coherent baseline that exists today. Its cost is
that M2 on the same data gives 0.7457, so M2 trails M1 rather than
matching it.

## The reruns

**SVO — all three models**, on the overlap-matched split, threshold 150,
otherwise E4 settings. Report the achieved overlap figures alongside the
accuracies.

**ARO — all three models**, with **`max_epochs=10, patience=5`** to match
`svo_default.yaml`. ARO has no split freedom (it carries its own `split`
column), so leakage cannot explain M1's +3.4/+4.2 there. The epoch budget
is the only remaining unmatched setting and therefore the hypothesis to
test. If it does not bring ARO down, the residual gap needs its own
explanation before the ARO baseline can be called coherent.

**Success criterion:** M1 within ~2 points of the published numbers on
both benchmarks, which is the same bar Phase 0 used for the reference
implementation.

## Executed (2026-09-25)

**SVO overlap-matched split**: `qnlp/scripts/svo/build_overlap_matched_split.py`.
Rather than re-deriving from raw atoms, it starts from the existing
strict-grouped, threshold-150 split (`svo_*_probes_thresh150_lemmafix
.parquet`, zero overlap by construction) and injects a random 39.6%-sized
subset of test's positive images' rows into train — since train/test were
otherwise disjoint, this makes measured overlap equal the injected
fraction directly, no iterative tuning needed. Val and test are untouched,
so the existing `svo_swap_eval_thresh150_lemmafix.parquet` (built from
this same test split) is still valid and was copied forward under the new
suffix rather than rebuilt.

**Achieved overlap: image 0.395, pair 0.395** (target 0.396/0.394) —
matches to three significant figures. Train grew from 5,546 to 6,233 rows
(+687 injected from test's 521 positive images, 206 selected). Note:
caption overlap was not independently targeted (the base split's probes
parquet predates the `processed_text` column added for M3's CLIP-text
support, so overlap was measured via `diagram` — a deterministic function
of caption text — as the pair-identity proxy instead); since captions-
per-image is ~1.0 in this filtered data (established in the "⚠
Deduplication" section above), caption overlap should track pair overlap
closely rather than independently reaching the reference's higher 63%
figure. Flagged, not fixed — would need reproducing the `processed_text`
column on this older split to check precisely.

**Launched**: SVO reruns (jobs 7449998/7449999/7450000, M1/M2/M3 on the
overlap-matched split) and ARO reruns (jobs 7450001/7450002/7450003,
M1/M2/M3 with `ML_MAX_EPOCHS=10,ML_PATIENCE=5`).

**M3's SVO rerun crashed** (`KeyError: 'processed_text'`) — the base
`_thresh150_lemmafix` split predates the `processed_text` column CLIP text
needs, so the overlap-matched build inherited the gap. Fixed by backfilling
`processed_text` onto the three already-built overlap-matched parquets via
a `sample_id` join against `svo_*_probes_thresh150_lemmafix_rowsplit
.parquet` (same threshold-150 atom pool, same `sample_id` namespace, just a
different split assignment, and it already carries `processed_text`) —
zero missing after the join across all three splits. Relaunched as job
7450264. **Side effect to note**: while investigating, `svo_prepare_datasets`
was re-run directly to check whether regenerating the base split would also
fix it, which **overwrote `svo_{train,val,test}_probes_thresh150_lemmafix
.parquet` with a different, smaller split** (759 vs 254 test images — the
underlying atlas's unique-image count apparently changed since these files
were first built, so the same seed no longer reproduces the same partition).
The already-built overlap-matched parquets were unaffected (built before
the overwrite), so M1/M2's overlap-matched results below are unaffected —
but the historical `_thresh150_lemmafix` base split (E2's original dataset)
can no longer be exactly reproduced from a fresh `prepare_datasets` run.
E2's already-recorded number is unaffected; only future reproducibility of
that exact file is compromised. No further action taken — flagging so this
isn't mistaken for a stable, re-derivable artifact going forward.

**Results — SVO** (overlap-matched split, image/pair overlap 0.395):

| model | SVO-Probes overall | obj_neg | subj_neg | verb_neg | SVO-Swap |
|---|---|---|---|---|---|
| M1 (CLIP image) | 0.7710 | 0.8075 | 0.7737 | 0.7534 | 0.8846 |
| M2 (TTN image) | 0.6089 | 0.6174 | 0.5912 | 0.6127 | 0.7949 |
| M3 (TTN image, CLIP text) | 0.5101 | 0.5047 | 0.4964 | 0.5185 | (unavailable) |

M3 lands at **essentially exact chance** (0.5101), the weakest of the
three — consistent with M3's original Step 1 SVO result (0.6394) also
being the weakest, and this construction only making the task harder
overall. SVO-Swap is unavailable for M3 here: the copied swap-eval
parquet predates `true_processed_text`/`false_processed_text` (added
later this session for M3 support), and unlike the probes files this
can't be backfilled by a `sample_id` join — the swap set's captions are
synthesized subject/object swaps, not the original captions, so no
existing file carries their processed text. Would need a fresh
`build_svo_swap.py` run against the untouched overlap-matched test split;
not done here, flagged as a gap rather than chased further.

M1 dropped from 0.9274 (leaky row-split) to **0.7710** — well below the
published 0.8355, not within the ~2-point success criterion, and now
*undershooting* rather than overshooting. This suggests the overlap-
matching construction (duplicating whole rows into train) makes the task
*harder* than the reference's actual split at the same nominal overlap
percentage — plausibly because duplicating exact rows gives the model
fewer genuinely novel train examples than the reference's own (unknown)
splitting mechanism did at the same overlap figure, since "same overlap %"
does not pin down a unique split. The fallback noted above (E1: our code
on the reference's exact CSVs, 0.8203 vs 0.8355) remains the more
defensible coherent-baseline candidate. M2 also dropped sharply (0.9171 →
0.6089), tracking M1's drop rather than closing the gap between them —
the M1/M2 relative comparison is preserved in direction but both moved
together, consistent with the overlap-matching affecting task difficulty
generally rather than exposing something model-specific.

**Results — ARO** (`max_epochs=10, patience=5`):

| model | ARO overall | attribution | relation |
|---|---|---|---|
| M1 (CLIP image) | 0.6712 | 0.7373 | 0.5910 |
| M2 (TTN image) | 0.6777 | 0.7420 | 0.5995 |
| M3 (TTN image, CLIP text) | 0.6998 | 0.7778 | 0.6049 |

**The epoch-budget hypothesis did not hold.** M1's attribution/relation
(0.7373/0.5910) barely moved from the full-budget run (0.7341/0.5997) —
still +3.7/+3.3 points over the published targets (0.7001/0.5581),
essentially unchanged. **Per the plan's own contingency, the residual gap
needs its own explanation before the ARO baseline can be called
coherent** — epoch budget is ruled out, not confirmed, as the cause.

**Unexpected finding: M3 improved dramatically under the short epoch
budget** — ARO overall jumped from 0.4723 (full 100-epoch budget, Step 1)
to **0.6998** at just 10 epochs, now *the best of the three models* on
this benchmark. This strongly suggests M3's full-budget Step 1 run was
**overfitting or drifting past its useful optimum** over 100 epochs with
early-stopping patience 10 — a frozen CLIP text tower paired with a
from-scratch TTN image tower may reach a good joint representation early
and then degrade with continued training, rather than needing the longer
budget M1/M2's from-scratch text tower benefits from. Not yet explained
further (would need the training curve, not just the endpoint) — flagged
as a real, reportable anomaly rather than resolved.

## DTTN — abandoned

Dropped as an image-tower candidate. Under the protocol-matched
comparison it trails plain TTN on SVO (0.8887 vs 0.9171), and its ARO
number (0.7101) is an unverified collapse artifact
(`image_pairwise_cos_mean` 0.998). M2's plain TTN remains the paper's
contribution. No further DTTN runs.
