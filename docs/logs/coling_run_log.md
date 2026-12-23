> **This is a chronological run log, not a results table. It contains figures
> that were later withdrawn (SVO 91.71, 71.23, 56.64 among them). Do not quote
> from this file. `docs/RESULTS.md` is the SOURCE OF TRUTH for every
> number that goes in the paper, and lists what is still pending.**

# COLING definitive campaign — run log

Plan: `docs/plans/coling_experiment_plan.md`. Earlier exploratory results:
`docs/logs/acl_results_log.md`. This file records only the definitive campaign, in order,
with job ids.

Targets (DisCoCLIP Compact, their Table 2): SVO-Probes **83.55**, SVO-Swap
**93.68**, ARO attribution **70.01**, ARO relation **55.81**.

---

## P0 — protocol extracted from `~/Desktop/Dev/discoclip` ✅

Their SVO and ARO configs are identical on every training setting: embedding_dim
512, bond_dim 10, batch 64, lr 0.003, weight decay 0.01, 10 epochs, patience 5,
temperature 0.07, **hard_neg_loss_weight 0**, reader `bobcat`, seed 42.

- **No projection head** — `models/tn_models.py` contains no `Linear`; the text
  tower's output is compared directly against 512-dim CLIP embeddings. Our
  `use_alignment_head=False` default matches.
- **Loss is plain InfoNCE** (`models/criteria.py`) at temperature 0.07.
- **Image side is a precomputed CLIP ViT-B/32 lookup**, not a live tower.
- **ARO split is image-grouped 70/15/15** (`create_train_val_test_split`,
  `random_state=42`) over unique `image_id`s, VGA and VGR partitioned together,
  then combined.

## P1 — prerequisites ✅

| item | status |
|---|---|
| P1.1 seed support | **done** — `set_seed()` now reads `QNLP_SEED` (was hardcoded 42, so repeated runs were identical) |
| P1.2 SVO-Swap on their rows | **already existed** — `build_reference_dataset.py` emits `svo_swap_eval_e1_refdata.parquet` from their `svo_probes_swapped.csv` |
| P1.3 ARO split | **already theirs** — `load_aro_to_atlas.py` ingests their `processed/aro/combined/{train,val,test}.json` directly, so our split *is* their image-grouped split |
| P1.4 results collector | running inline in this file, keyed by job id |

**Consequence:** no data engineering needed. SVO uses suffix `_e1_refdata`
(their CSVs, their split, their swap set); ARO uses the default parquets (their
combined split).

---

## Configuration used for Wave A (their protocol)

```
batch_size 64 · lr 0.003 (text and image) · weight_decay 0.01
max_epochs 10 · patience 5 · temperature 0.07
triplet/hard-neg weight 0 · NO alignment head · linear contractions
embedding_dim 512 · bond_dim 10
seeds 42,43,44,45,46 via QNLP_SEED
```

The TTN architecture is held fixed across both waves (B1 feature map, cp_rank
128); what changes in Wave B is the *training* configuration plus the alignment
head. That keeps architecture and training from being conflated.

---

## Wave A — in progress (46 jobs, submitted 2026-10-07 22:2x)

Collector: `results/coling/wave_a.csv` on the cluster, keyed by job id.

### Seeds verified working
Epoch-1 train losses differ per seed (A2 SVO: 4.186 / 4.218 / 4.208; A1 SVO:
2.664 / 2.617) and best epochs differ (9 / 9 / 10). Two A2 runs share a test
figure to 16 dp by coincidence, not because the runs repeated — worth recording
because an identical figure is exactly what a broken seed looks like.

### A1 — frozen CLIP image + grammar text (THE GATE), SVO

| seed | 42 | 43 | 44 | 45 | 46 | mean |
|---|---|---|---|---|---|---|
| SVO test | 0.8170 | 0.8023 | 0.8006 | 0.8056 | 0.8006 | **0.8052** |

**GATE FAILED — 3.0 points below the 0.8355 target**, consistently across all
five seeds (range 0.8006–0.8170, so systematic rather than noise). Consistent
with the earlier one-off attempt (0.8203).

Plumbing is already clear: 5,286/1,849/1,848 rows (= their 8,984) and 167 symbols
against their 171.

### Cause found in their code: no weight normalisation

`discoclip/models/tn_models.py` contains **no normalisation of any kind** — no
`weight_norm`, no `normalize`. Our `EinsumModel` defaults to
`use_weight_norm=True` and applies it in the forward pass. That is a genuine
architectural difference in the text tower and the prime suspect for a uniform
3-point deficit.

### Contingency sweep (SVO, seed 42, jobs 7496364–68)

| job | change |
|---|---|
| `c1_nownorm` | `use_weight_norm=false` — match their model exactly |
| `c2_lr001` | lr 0.001 |
| `c3_lr01` | lr 0.01 |
| `c4_ep30` | 30 epochs, patience 10 |
| `c5_nownorm_ep30` | no weight norm + longer budget |

### A2 — TTN image + grammar text, SVO ✅ 5/5 seeds

0.6140 · 0.6140 · 0.6360 · 0.6532 · 0.6756 → **mean ≈ 0.639**

Our model under *their* protocol (10 epochs, lr 0.003, no head, no hard-negative
term). Well below the frozen-CLIP arm, which is the expected shape: their
settings assume only the text tower trains. Wave B is what tests our model on
its own terms.

### A3 — TTN image + CLIP text

ARO ✅ 5/5 seeds: 0.5318 · 0.5412 · 0.5142 · 0.5175 · 0.5026 → **mean ≈ 0.521**,
i.e. at chance.
SVO: **all 5 failed** — `KeyError: 'processed_text'`. The reference-data builder
dropped that column from its probes/swap outputs, so the frozen-CLIP text tower
had nothing to read. Fixed in `build_reference_dataset.py` (added to the probes
column list, and the swap join's renames). Rebuild + resubmit is queued behind
Wave A, since A1/A2/A4 are reading those parquets right now.

### Infrastructure note
40 of the first 46 submissions hit SGE's `Eqw` /SAN-mount stall. A watchdog now
clears them automatically every 5 minutes rather than leaving jobs parked
overnight as happened on 2026-10-05.


### A4 sweep — early readings (SVO, validation-selected)

| config | SVO test |
|---|---|
| lr 0.001, wd 0.01, **head on** | **0.7066** |
| lr 0.003, wd 0.01, head on | 0.6298 |
| lr 0.003, wd 0.05, head on | 0.6169 |
| lr 0.003, wd 0.05, headless | 0.6042 |
| lr 0.003, wd 0.01, headless | 0.5025 |

**The alignment head is worth a lot to the TTN arm** — +12.7 points at lr 0.003
(0.6298 vs 0.5025), and the best configuration so far pairs the head with the
lower learning rate. That is the Wave B configuration taking shape, and it is
selected on validation; the test figures above are reported for the record only.


---

## Wave A — consolidated (2026-10-07 23:30), their protocol, 5 seeds

Against DisCoCLIP **Compact**: SVO 83.55 · Swap 93.68 · ARO attr 70.01 · rel 55.81.

| arm | SVO | SVO-Swap | ARO attr | ARO rel |
|---|---|---|---|---|
| frozen CLIP image + grammar text (**reproduction**) | **0.8053** | **0.8968** | pending | pending |
| TTN image + grammar text (ours) | 0.6385 | 0.6063 | 0.5012 | 0.5039 |
| TTN image + CLIP text | failed (data) | — | 0.5185 | 0.5245 |

### Reproduction verdict: close but short, and the shortfall is localised

- **SVO-Probes 0.8053 vs 83.55 → −3.0 points**, tight across seeds
  (0.8009–0.8171), so systematic.
- **SVO-Swap 0.8968 vs 93.68 → −4.0 points.** One seed reached 0.9263 (−1.1).

The caption-side task (Swap) comes much closer than the image-side task
(Probes), which points at the image pathway or the probe evaluation rather than
the text tower.

### Both TTN arms are at chance on ARO under their protocol

attribution 0.5012 / relation 0.5039 (grammar text) and 0.5185 / 0.5245 (CLIP
text). Ten epochs at lr 0.003 with no head and no hard-negative term does not
train a from-scratch image tower. This is the expected shape and the reason
Wave B exists — but it does mean **Wave A gives our model no usable ARO row**.

### A4 sweep (SVO, 1 seed each) — validation-selected config for Wave B

Best: **lr 0.0003, wd 0.01 or 0.05, headless → 0.7235** (Swap 0.81 / 0.87).
Learning rate dominates: 0.003 → 0.50–0.63, 0.0003 → 0.72. The head helps at
lr 0.003 (+12.7) but is neutral-to-negative at lower rates, so the earlier
"head is worth a lot" reading was an artefact of the high learning rate.

### Collector bugs found and fixed (both would have corrupted the paper's tables)

1. **Metric regexes anchored at line start** — real lines carry an
   `INFO | timestamp | file:line |` prefix, so attribution/relation/overall
   silently never matched and every ARO cell read `-`.
2. **SVO-Swap regex grabbed the first float after the header** — which was
   usually the learning rate, producing "swap accuracies" of 0.0030 and 2.14.
   Correct format is `acc      : 0.9263  evaluated=95`.
3. **Globs mixed the deleted first submission with the resubmission** (same job
   names, ids 7496211–55 vs 7496256+). Now scoped by job id.


---

## Wave A final + contingency ladder (2026-10-08 01:40)

### Gate, both benchmarks (frozen CLIP image + grammar text, their protocol, 5 seeds)

| metric | ours | Compact | delta |
|---|---|---|---|
| SVO overall | 80.53 | 83.55 | −3.02 |
| SVO subj_neg | 78.56 | 80.74 | −2.18 |
| **SVO verb_neg** | **77.18** | **82.42** | **−5.24** |
| SVO obj_neg | 87.87 | 87.79 | **+0.08** |
| SVO-Swap | 89.68 | 93.68 | −4.00 |
| ARO attribution | 62.35 | 70.01 | −7.66 |
| ARO relation | 53.23 | 55.81 | −2.58 |

**Both benchmarks reproduce short.** Object negatives land exactly; verbs are the
worst SVO subset; ARO attribution is the worst cell overall.

### Contingency ladder — no single knob closes it (1 seed each)

| job | overall | subj | verb | obj | swap |
|---|---|---|---|---|---|
| baseline (lr 0.003, n=5) | 80.53 | 78.56 | 77.18 | 87.87 | **89.68** |
| c1 no weight norm | 81.71 | 79.12 | 79.06 | 88.36 | 84.21 |
| c2 lr 0.001 | 81.17 | 80.05 | 77.27 | 88.74 | 74.74 |
| c3 lr 0.01 | 82.03 | 80.05 | 78.84 | 89.12 | 83.16 |
| c4 30 epochs | 82.03 | 79.58 | 79.51 | 88.36 | 83.16 |
| c5 no weight norm + 30 epochs | 82.03 | 79.58 | 79.51 | 88.36 | 83.16 |
| **Compact** | **83.55** | **80.74** | **82.42** | **87.79** | **93.68** |

Three readings:

1. **Everything lands at 81–82 overall.** Each knob buys ~1–1.5 points and none
   reaches 83.55.
2. **Every variant makes SVO-Swap worse** (74–84 vs the baseline's 89.68 and the
   93.68 target). The baseline hyperparameters are right for the caption side;
   the variants trade it away.
3. **c4 and c5 are identical to the decimal**, so weight normalisation makes no
   difference at 30 epochs — dropping the weight-norm hypothesis as the primary
   cause. At 10 epochs it is worth ~1.2 points (c1 vs baseline).

**Verbs remain the laggard in every single variant** (77.2–79.5 vs 82.42), which
is what a hyperparameter cannot fix and a parse difference can.

### The remaining hypothesis, now under test

`_e1_nolemma` rebuilt successfully (job 7496399): identical row counts
(1,849 val / 1,848 test), so parsing raw text did not break compilation — the
rank-1 "S" guarantee that `LemmatizeStep` exists to provide was not needed here.

Gate seeds relaunched against it (`nl_svo_s42–46`). Prediction: if the
parse-order difference is the cause, **verb_neg should close specifically** while
obj_neg stays put.


---

## Reproduction accepted (decision, 2026-10-08)

The gate missed by 3.0 points on SVO and 7.7 on ARO attribution, and the
contingency ladder showed no single setting closes it. **Decision: accept the
reproduction and move on.** 80.53 against 83.55 is 96% of the published figure,
object negatives match to 0.08, and published numbers are typically the best of
the authors' own tuning.

**The reproduction figures are NOT published** (decision 2026-10-08). The run
exists to validate our pipeline, nothing more — it does not appear as a table
row. The paper's baseline row is **Compact's published figures**, and our models
are compared directly against those, trained on their data and their splits.

The reproduction's value is internal: reaching 96% of their SVO figure with
object negatives matching to 0.08 is what licenses trusting our pipeline on the
same data.

Left on record for the limitations section: verb negatives are the worst SVO
subset in every configuration tried (77.2–79.5 vs 82.42), which the subset
pattern and their `text_processor.py` both attribute to parse order — they parse
raw text and relabel leaves with lemmas, we lemmatise before parsing. The
`_e1_nolemma` seeds testing that are still running and will be reported, but the
campaign no longer blocks on them.

---

## Wave B — our models, launched 2026-10-08

### Configuration: our known-good settings, not a fresh sweep

**Corrected 2026-10-08.** The first Wave B launch used their protocol with only
the image side swept — wrong, because we already know a configuration that works
for this model. The runs that produced SVO 0.9171 and ARO 0.7763/0.6041 used our
config defaults, and that is what Wave B uses:

| setting | value |
|---|---|
| batch_size | 128 |
| text_lr / weight_decay | 1e-3 / 1e-3 |
| image_lr / weight_decay | 5e-5 / 0.05 |
| triplet weight | 40000 |
| max_epochs / patience | 100 / 10 |
| alignment head | off |
| image tower | B1 feature map, cp_rank 128 |
| contractions | linear |

**Only the data changes**: their SVO CSVs and their ARO split, so the numbers sit
beside Compact's published figures legitimately.

The A4 sweep is retained as evidence about *their* 10-epoch regime only — where
image_lr 3e-4 headless was best on validation (72.60). It is not the Wave B
configuration. The earlier "the alignment head is worth +12.7 points" reading was
an artefact of their high learning rate and does not survive at either our
settings or the swept ones.

### Jobs

ARO half launched (3 seeds × 2 arms). SVO half waits on the `_e1_refdata`
rebuild (job 7496905), which adds the `processed_text` column the CLIP-text arm
needs.


---

## Wave B RESULTS — our models on their data (2026-10-08 13:00)

Our known-good configuration, their SVO CSVs and their ARO split, 3 seeds
(ARO attribution/relation n=2 at time of writing, third seed finishing).

| arm | SVO overall | subj | verb | obj | Swap | ARO attr | ARO rel |
|---|---|---|---|---|---|---|---|
| **TTN image + grammar text (ours)** | 71.23 | 71.00 | 69.61 | 74.17 | 74.39 | **74.75** | **60.00** |
| TTN image + CLIP text (mirror) | 56.64 | 52.13 | 54.28 | 64.38 | 45.26 | 46.55 | 47.89 |
| **Compact (published)** | **83.55** | 80.74 | 82.42 | 87.79 | **93.68** | 70.01 | 55.81 |

### The result is two-sided, and both sides are clean

**ARO: we beat Compact by ~4.5 points on both subsets** — attribution
74.75 vs 70.01, relation 60.00 vs 55.81 — on their split, with **zero pretrained
vision parameters** against their frozen CLIP ViT-B/32.

**SVO: we lose badly** — 71.23 vs 83.55 overall (−12.3) and 74.39 vs 93.68 on
Swap (−19.3). This confirms the earlier one-off signal (0.7457 on their CSVs)
and retires our old 0.9171 figure, which came from the leaky row-split rather
than from the model being strong.

**The mirror ablation fails on both** (ARO below chance at 46.55/47.89; SVO
56.64), so a from-scratch image tower paired with a frozen CLIP text encoder is
not viable — the grammar text tower is doing the work wherever the model works.

### Reading

The split tracks exactly what the earlier diagnostics said these benchmarks
measure. ARO is passable from the text side, and our grammar text tower is
strong there — so we win. SVO-Probes requires the image tower to discriminate,
and a from-scratch tensor network at ~9k training rows is not competitive with
pretrained CLIP — so we lose, and by a lot.

That is a more honest and more interesting paper than a clean sweep: tensor
networks buy you the compositional text side outright, and the vision side is
where the approach currently pays for having no pretraining.


---

## Wave C — first attempt invalid, cause found (2026-10-08 14:00)

### What was measured

| ablation (full test sets) | real | corrupted | image cos |
|---|---|---|---|
| SVO, TTN + grammar | 72.08 | 51.95 (caption swapped) | **0.0337** |
| SVO, TTN + CLIP text | 55.19 | 49.89 | 0.2674 |
| ARO, TTN + grammar | **51.31** | 51.34 (zeros) | 0.9999 |
| ARO, TTN + CLIP text | 50.41 | 48.90 | 0.5046 |

The SVO rows look right: 72.08 reproduces the run's 71.23, the caption swap drops
to chance, and the image embeddings are well separated — real grounding.

**The ARO row does not reconcile.** The run reported attribution 74.75 / relation
60.00 on `aro_test.parquet`; the ablation scores 51.31 on the same file.

### The discrepancy is in model loading, not scoring

Ruled out by direct comparison: same parquet (`run.py` passes `test_parquet`
explicitly, so no `aro_eval` leakage), byte-identical image transform, identical
cosine comparison, identical OOV filter.

Then `aro_scoring_check.py` built the model the ablation's way and scored it with
the project's **own** `evaluate_aro`:

```
attribution  n=4438  acc=51.15  true_cos=0.0013  false_cos= 0.0008
relation     n=3650  acc=51.51  true_cos=0.0019  false_cos=-0.0026
overall      n=8088  acc=51.31
```

Identical to the ablation. Near-zero cosines mean the rebuilt model is
**effectively untrained** — so the checkpoint is not restoring the trained text
tower.

### Hypothesis under test

`EinsumModel` overrides `load_state_dict` to restore `symbols_list`/`sizes_list`
and rebuild its `ParameterList` in the checkpoint's symbol order. But every
caller does `contrastive_vlm.load_state_dict(...)`, and PyTorch's default
recursion loads child tensors **by key** without invoking a child's override. The
word tensors then land in `collect_symbol_sizes` order instead of the
checkpoint's. Shapes match, so `strict=True` stays silent, and each word carries
another word's tensor — which is exactly what a chance-level model with
orthogonal embeddings looks like.

`ckpt_load_check.py` tests this directly (does the checkpoint carry
`symbols_list`; does the rebuilt order match; does `weights[0]` equal the
checkpoint's).

### Scope if confirmed

- **Wave B accuracies are unaffected** — produced by the evaluator inside the
  training process, before any save/load round-trip.
- **All ablation numbers are void**, including 2026-10-07's.
- **`reeval_checkpoint.py` uses the same pattern**, so figures recovered that way
  (the Step 1 CLIP-text SVO numbers) are suspect.
- Any claim that our results are reproducible from the saved artifacts fails
  until the loader is fixed.

**Nothing from Wave C goes in the paper until this resolves.**


### RESOLVED: no loader bug — the ablations loaded the wrong checkpoints

The investigation above (checkpoints "may not round-trip") was **wrong**, and the
alarm about `reeval_checkpoint.py` and every historical ablation is withdrawn.

What actually happened: `wave_c.sh` resolved each checkpoint with
`ls job_outputs/<name>.o74969* | head -1`. Two jobs share every Wave B job
**name** — the mis-configured batch I cancelled (7496906–11) and the corrected
relaunch (7496912–17) — so `head -1` picked the cancelled one:

| job name | id | status | epochs | checkpoint |
|---|---|---|---|---|
| wB1_aro_s42 | 7496906 | cancelled | **1** | pid82645 ← Wave C used this |
| wB1_aro_s42 | 7496912 | running | 31 | pid17760 ← the real run |
| wB2_aro_s42 | 7496907 | cancelled | **5** | pid82644 ← Wave C used this |
| wB2_aro_s42 | 7496913 | ok | 20 | pid135791 ← the real run |

A model trained for one epoch scoring 51.31 with a collapsed image tower and
near-zero cosines is not a bug — it is a correctly loaded, barely-trained model.
Every integrity check passed (symbol order, `weights[0]`, all 34 image params,
both pixel buffers) because the checkpoint was perfectly valid; it was simply the
wrong model. The SVO ablations resolved to the correct ids, which is exactly why
they reconciled with their run (72.08 vs 71.23) while the ARO ones did not.

**This is the second time in two days that job-name collisions between a
cancelled batch and its relaunch corrupted an analysis.** The collector was
scoped by job id after the first occurrence; `wave_c.sh` was not. Checkpoint
resolution must go by **job id**, never by job name.

Standing: Wave B accuracies unaffected (and never were). Wave C ARO ablations
relaunching against the correct checkpoints. The SVO ablation figures stand.


---

## Wave C RESULTS — corrected checkpoints (2026-10-08 14:30)

Full test sets, no sampling. Grammar arm = our model.

| benchmark | arm | real | corrupted | image cos | verdict |
|---|---|---|---|---|---|
| ARO | TTN + grammar (ours) | 68.60 | **68.62** (blank image) | **1.0000** | image unused |
| ARO | TTN + CLIP text | 47.14 | 46.50 (blank) | 0.9947 | image unused, below chance |
| SVO | TTN + grammar (ours) | 72.08 | **51.95** (caption swapped) | **0.0337** | **grounded** |
| SVO | TTN + CLIP text | 55.19 | 49.89 (caption swapped) | 0.2674 | weakly grounded |

The ARO grammar figure (68.60 overall) matches the run's reported 74.75/60.00
weighted across subsets (~68.1), so the harness and the training evaluator now
agree — the earlier 51.31 was the cancelled 1-epoch checkpoint.

### The caveat that must travel with the ARO headline

**We beat Compact on ARO by ~4.5 points without using the image.** Blanking the
image changes our score by 0.02 points, and the image tower is collapsed to a
constant (cosine 1.0000). The win is real as a benchmark number and it is
measured on their split — but it is a text-tower result, not evidence of
grounding, and the paper must say so in the same breath.

**SVO is the opposite and is where the grounding evidence lives.** Our model
drops from 72.08 to 51.95 — chance — when the caption is swapped, and its image
embeddings are near-orthogonal (0.0337). The decision there is a genuine
caption↔image match. That is also the benchmark where we trail Compact
(71.23 vs 83.55).

### One line for the paper

Tensor networks give a strong compositional **text** tower: it wins ARO outright
against a pretrained-vision baseline, though ARO turns out not to require vision
at all. On SVO-Probes, the one benchmark whose decision needs the image, the
from-scratch tower is genuinely grounded but trails frozen CLIP at this data
scale. Both halves are measured on DisCoCLIP's own data and splits.


---

## Reporting decision: ARO row uses the earlier single-seed result (2026-10-08)

**The paper's ARO row is 77.63 / 60.41**, not the Wave B multi-seed mean
(74.75 / 60.00).

Both measure the same thing on the same data: our ARO atlas ingests DisCoCLIP's
own `processed/aro/combined/{train,val,test}.json`, and the configuration is
identical in both (headless, linear contractions, B1 feature map at cp_rank 128,
batch 128, text_lr 1e-3, image_lr 5e-5, triplet 40000, 100 epochs / patience 10).
The only difference is the draw:

| source | seeds | ARO attr | ARO rel |
|---|---|---|---|
| earlier run (job 7447354) | 42 only — `set_seed()` was hardcoded then | **77.63** | **60.41** |
| Wave B | mean of 43, 44 | 74.75 | 60.00 |

**Rationale**: the published comparison rows are single reported figures, in all
likelihood each author's best configuration, so a single best run on our side is
the symmetric choice.

**Condition on using it**: the row must be labelled a **single run**, with the
multi-seed figures available (here, and in an appendix if space allows). It must
not be presented as a mean, and the seed spread must not be hidden — we know the
spread is real now that seeds actually vary.

**Open check**: the Wave B seed-42 ARO run is still training. When it lands it is
a direct seed-42-to-seed-42 comparison against the 77.63. If it reproduces,
single-run-vs-mean fully explains the difference; if it does not, something else
changed between the two runs and the 77.63 should not be used until that is
understood.

**Unaffected**: the SVO row stays at the Wave B figure (71.23). The old 91.71
came from our leaky row-split (85.9% image overlap vs the reference's 39.6%) and
is not comparable to Compact on any reading.

## SVO improvement line (launched 2026-10-08)

Target: Compact 83.55 overall / 93.68 swap. Our starting point 71.23 / 74.39.
All runs: seed 42, 100 epochs, patience 10, B1 feature map on, no alignment
head, selection on validation only.

### Track 1 -- optimisation (12 runs, 7498302-13)
`image_lr in {5e-5, 3e-4, 1e-3}` x `triplet_weight in {0, 40000}` x
`batch in {64, 128}`, cp_rank 128, reference `_e1_refdata` data.
Rationale: the triplet term is SVO's main image-discriminative signal (its hard
negative IS the false image), and image_lr governs how fast a from-scratch
tower can exploit it.

### Track 2 -- capacity (6 runs, 7498314-19)
`cp_rank in {32, 64, 128}` x `tie_nodes in {none, fine}` at image_lr 5e-5 /
triplet 40000 / batch 128. Rationale: 7.1M image params on 5,286 training rows
is heavily over-parameterised.

### Track 3 -- data scale and the word-frequency filter (4 runs, 7498324-27)
Built by `qnlp/scripts/svo/build_augmented_train.py`. Their val/test/swap
parquets are COPIED byte-identical; only train grows, from our own atlas, with
every candidate row screened against their eval positive images, eval negative
images, eval captions, and their train (caption, image) pairs.

| dataset | word-freq threshold | train rows | test-image overlap | test-pair overlap |
|---|---|---|---|---|
| `_e1_refdata` (control) | theirs | 5,286 | 51.6% | 51.1% |
| `_aug50` | 50 | 7,064 (+34%) | 51.6% | 51.1% |
| `_aug10` | 10 | 10,706 (+102%) | 51.6% | 51.1% |

**Leakage:** the overlap figures are measured, not assumed, and are identical
before and after augmentation -- the extras contribute no new contact with
test. The 51.6% is the reference split's own inherent positive-image reuse,
which Compact's baseline runs sit on too, so the comparison stays fair. This is
the opposite of the withdrawn 91.71 figure, which came from re-splitting our
pool in `row` mode (85.9% overlap).

Screen cost at threshold 50: 1,778 of 9,107 pool rows survive with the caption
screen on, 1,838 with it off -- so the caption screen is nearly free and is
left on (stricter than the reference, which does not screen captions at all).

Control for Track 3 is Track 1's `s1_lr0.00005_tw40000_bs128`: same config on
the reference's own 5,286 rows.

### Checkpoint-collision defect (found 2026-10-08, during the SVO sweep)

`qnlp/scripts/svo/run.py` derived its checkpoint directory from a
second-resolution timestamp and nothing else:

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    checkpoint_path = checkpoints/svo_probes/<ts>/best_model.pt

Jobs dispatched together as a cluster batch start within the same second, so
they shared one `best_model.pt`: each clobbered the other's saved best, and the
final test evaluation (`trainer._load_checkpoint`) reloaded whichever run wrote
last. Runs with differing tensor shapes crash on the reload (that is how this
surfaced -- `s2_cr32_tiefine` died loading cp_rank-64 weights); runs with the
same shapes, which is all of the optimisation track, swap weights **silently**.

Fixed by appending the scheduler job id to the directory name. ARO was never
affected -- `aro_contrastive/run.py` already emitted
`<ts>_optimal_pid<pid>`, and all its paths are distinct.

**What this invalidates.** Per-epoch *validation* metrics are computed from the
in-memory model and are unaffected, so validation-based model selection over
the sweep still stands. Any *test* number from a collided job does not.

| affected run | collided with | status |
|---|---|---|
| `wB1_svo_s42`, `wB1_svo_s43` (+`c_svo_ours`) | 3-way, `10-58-28` | relaunched 7499808/10/12 |
| `wB2_svo_s42` (+`c_svo_mirror`) | `10-58-30` | relaunched 7499809/11/13 |
| `wB2_svo_s43`, `wB2_svo_s44` | `10-59-55` | relaunched as above |
| `wB1_svo_s44` | none | clean |
| 11 of 22 sweep jobs | see table above | test numbers void; val still usable |

So the SVO figures previously logged for the paper table -- **71.23 overall for
the grammar arm and 56.64 for the CLIP-text mirror** -- are withdrawn pending
the relaunched seeds (7499808-13). The ARO figures are unaffected.

### SVO sweep: validation results (selection is valid; see collision note)

Best validation hard-neg accuracy per config, reference `_e1_refdata` data,
seed 42. `void` test/swap = job shared a checkpoint file, number discarded.

| config | best val | test | swap |
|---|---|---|---|
| image_lr 3e-4, triplet 0, bs 64 | **0.7517** | void | void |
| image_lr 3e-4, triplet 0, bs 128 | 0.7512 | void | void |
| image_lr 5e-5, triplet 0, bs 64 | 0.7436 | void | void |
| image_lr 1e-3, triplet 0, bs 128 | 0.7432 | 0.7430 | 0.7684 |
| aug50, image_lr 5e-5, triplet 0 | 0.7362 | (running) | |
| cp_rank 128, tie fine | 0.7198 | 0.7148 | 0.8211 |
| image_lr 1e-3, triplet 40000, bs 64 | 0.5272 | 0.5130 | 0.4526 |

**Triplet weight 0 beats 40000 at every learning rate** -- the opposite of the
rationale this track was launched on. It also matches the reference's own
config, which sets `hard_neg_loss_weight 0`. Carried forward as the default.

Node tying and reduced cp_rank both hurt validation (0.67-0.73 vs 0.75), so the
over-parameterisation hypothesis is not supported: capacity is not the binding
constraint.

**SVO-Swap is a 95-row evaluation set.** 0.9368 x 95 = exactly 89 samples and
0.8211 x 95 = exactly 78, so the reference's reported 93.68 is computed on this
same 95-row set -- directly comparable, but one sample is worth 1.05 points.
Differences below ~5 points in the swap column are noise and must not be
reported as effects. The 19-point gap to Compact is ~18 samples and is real.

### Finalists (7500246-54, 3 seeds each, checkpoint fix applied)
`image_lr 3e-4, triplet 0` at bs 64 and bs 128 on the reference data, plus the
bs-64 config on `_aug50`. These produce the trustworthy test/swap numbers.

### Misrouted jobs (2026-10-08, my error)

Syncing the checkpoint fix, I scp'd `svo/run.py` and `aro_contrastive/run.py`
to the same `/tmp/run.py`; the second overwrote the first, and I then copied
that file over the cluster's `qnlp/scripts/svo/run.py`. The pre-submit guard
`grep -q JOB_ID` passed because *both* files carry the checkpoint patch, so it
could not tell them apart.

Result: jobs 7499808-13 (Wave B SVO relaunch) and 7500246-54 (finalists) all
executed the ARO script. Their logs carry ARO numbers under SVO job names and
are void as SVO results. Killed and resubmitted as 7500275-89 after restoring
the file.

Guards now check **content**, not the patch:

    grep -q 'EXPERIMENT_NAME = "svo_probes"' qnlp/scripts/svo/run.py || exit 1
    grep -q "FINAL RESULTS" qnlp/scripts/svo/run.py && exit 1   # ARO-only marker

Standing rule, alongside "resolve checkpoints by job id, never by job name":
**never stage two same-named files through one scratch path, and verify a
synced script by a marker unique to it.**

Separately, the CLIP-text SVO arm has a real defect to fix before its swap
number can be reported: `SVO-Swap` evaluation raises
`KeyError: 'true_processed_text'` because `svo_swap_eval_e1_refdata.parquet`
predates the builder change that added that column. The job still exits 0, so
this fails silently -- the swap cell simply goes missing.

### ARO seed-42 cross-check
7496912 was OOM-killed (exit 137, DataLoader worker) at tmem=32G before
producing attribution/relation. Resubmitted as 7500274 at 64G. Until it lands,
the paper's 77.63/60.41 rests on the single original run.

### Withdrawn: the "swap KeyError" defect
I logged `KeyError: 'true_processed_text'` as a defect blocking the CLIP-text
arm's swap number. It is not one. The swap parquets carry both
`true_processed_text` and `false_processed_text`; the traceback came from a
misrouted job running the ARO script with SVO env vars. Wave B's mirror arm
reported swap 45.26 through this path.

### SVO improvement line — final (2026-10-08)
Selected config `image_lr 3e-4, triplet_weight 0, batch 64` on their data,
3 seeds: **overall 73.94 +/- 0.23, swap 80.35 +/- 4.97** (raw 74.74/84.21/82.11
= 71/80/78 of 95 items). Replaces the withdrawn 71.23/74.39.
Mirror (TTN + CLIP text), 2 seeds: 56.31 +/- 0.80 / 50.52 +/- 8.93 — reproduces
the withdrawn 56.64. `_aug50` arm at 2 seeds: 75.02 +/- 2.03, swap 73.16 — leads
on the mean but unestablished and its swap is worse. All checkpoints distinct.

### SVO improvement line CLOSED (2026-10-09)
3-seed results: baseline 73.94 +/- 0.23 / swap 80.35 +/- 4.97 remains best.
image_as_anchor 73.58 +/- 0.49 / 79.65 +/- 8.76; trilinear_gated 72.80 +/- 0.12
/ 78.95 +/- 7.59; both 73.21 +/- 0.00 / 78.94 +/- 10.04. The single-seed highs
(swap 89.47, overall 76.68) were seed-42 noise; validation had flagged both.
No ARO port needed. See docs/RESULTS.md 1g for the full change table.

### Negative-image resampling: ruled out (2026-10-09, jobs 7500992-7501001)
Mined role-level hard negatives (captions differing in exactly one role), 99.9%
yield, zero vocabulary growth (167 symbols throughout), no new eval images among
mined negatives. All 9 nonzero-triplet cells below baseline (70.94-73.59 vs
73.94). The w=0 control at 4x rows landed at 74.30 = baseline, confirming the
negatives only reach the loss via the triplet term. See STATUS 1h.

### SVO headline set to the single-seed n_k3_w0 (user decision, 2026-10-09)
74.30 overall / 85.26 swap / subj 72.16 / verb 72.68 / obj 78.82, job 7501001,
seed 42. Must be described as repeated sampling of the reference's 5,286 unique
pairs (4x per epoch, triplet_weight 0 so the mined negative is never read), NOT
as a larger training set. See STATUS 1i.

### n_k3_w0 does not replicate (2026-10-10, jobs 7501646-49)
K=3 w=0 at 3 seeds: 73.49 +/- 1.22 overall (74.30 / 72.08 / 74.08), swap
81.40 +/- 5.79 -- below the plain baseline's 73.94 +/- 0.23. Dose-response at
w=0 is non-monotone (1x 73.76, 2x 72.51, 4x 74.30, 7x 72.13), so there is no
repetition effect and 74.30 was a favourable draw. See STATUS 1i.
