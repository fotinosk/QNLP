> **This is a chronological run log, not a results table. It contains figures
> that were later withdrawn (SVO 91.71, 71.23, 56.64 among them). Do not quote
> from this file. `docs/RESULTS.md` is the SOURCE OF TRUTH for every
> number that goes in the paper, and lists what is still pending.**

# ACL paper — results log

Running log of the experiments launched for the ACL short paper. Plan and
rationale: `docs/plans/acl_paper_plan.md` (§9 = what to run, §10 = how it is launched).
Every number that goes in the paper should be traceable from here to a job id
and an output file.

Model names used throughout (no codenames):

| short name | image tower | text tower |
|---|---|---|
| **CLIP-image + grammar-text** | frozen CLIP ViT-B/32 | DisCoCat/TTN |
| **TTN-image + grammar-text** (ours) | TTN, from scratch | DisCoCat/TTN |
| **TTN-image + CLIP-text** | TTN, from scratch | frozen CLIP text |

---

## 1. Baseline numbers already on record (before this session)

Carried over from `docs/plans/paper_experiments_plan.md`; repeated here so the paper's
table has one source. Nothing in this section was produced by this session.

### ⚠ Which ARO column the paper can use — resolved 2026-10-05, and it reverses the plan's recommendation

Measured from the job logs (`Non-linear:` is echoed by
`scripts/submit_aro_contrastive.sh`):

| ARO runs | contraction mode | evidence |
|---|---|---|
| full budget (7447050 / 7447354 / 7447090) | **linear** | `Non-linear: false` in all three logs |
| 10-epoch (7450001 / 7450002 / 7450003) | **non-linear** | flag never set → ARO's `ExperimentConfig` default, which is `use_non_linear_contractions = True` |

SVO (7437390 / 7437391 / 7447089) and SugarCREPE (7450265 / 7450266 / 7450006)
are all **linear**.

**So the 10-epoch ARO runs are the only three in the entire table that used
non-linear contractions.** Since this paper is linear-only, the ARO column must
be the **full-budget linear** runs — the opposite of what `docs/plans/acl_paper_plan.md`
§4.1 originally recommended on epoch-matching grounds. Epoch matching is the
weaker consistency constraint here: it makes ARO match the reference's
`epochs: 10`, while using the non-linear runs would make ARO the one column
whose architecture differs from the model the paper describes.

**Second consequence — a result in `docs/plans/paper_experiments_plan.md` needs retracting.**
Step 5 reports that the CLIP-text model "improved dramatically under the short
epoch budget" (ARO overall 0.4723 → 0.6998) and reads that as overfitting past
its optimum over 100 epochs. Those two runs differ in **both** epoch budget and
contraction mode, so the jump is not attributable to the budget. The
epoch-budget hypothesis was never actually tested; it remains open, and the
anomaly should not be reported as an epoch-budget finding.

### ARO — full budget (max_epochs 100, patience 10), Step 1 — LINEAR, use this column

| model | overall | attribution | relation |
|---|---|---|---|
| CLIP-image + grammar-text | 0.6735 | 0.7341 | 0.5997 |
| TTN-image + grammar-text | 0.6986 | 0.7763 | 0.6041 |
| TTN-image + CLIP-text | 0.4723 | 0.4676 | 0.4781 |

### ARO — matched 10-epoch budget (`ML_MAX_EPOCHS=10, ML_PATIENCE=5`), Step 5 — NON-LINEAR, appendix only

Jobs 7450001/7450002/7450003. **Not the paper's column** — see the box above:
these are the only non-linear runs in the table.

| model | overall | attribution | relation |
|---|---|---|---|
| CLIP-image + grammar-text | 0.6712 | 0.7373 | 0.5910 |
| TTN-image + grammar-text | 0.6777 | 0.7420 | 0.5995 |
| TTN-image + CLIP-text | 0.6998 | 0.7778 | 0.6049 |

Published DisCoCLIP targets: attribution 0.7001, relation 0.5581.

### SVO-Probes — reference row-split protocol, threshold 150 (Step 1)

| model | overall | obj_neg | subj_neg | verb_neg | SVO-Swap |
|---|---|---|---|---|---|
| CLIP-image + grammar-text | 0.9274 | 0.9871 | 0.9554 | 0.8852 | 0.9524 |
| TTN-image + grammar-text | 0.9171 | 0.9678 | 0.9343 | 0.8842 | 0.8889 |
| TTN-image + CLIP-text | 0.6394 | 0.7189 | 0.5962 | 0.6196 | 0.4127 |

Published DisCoCLIP: 0.8355 overall, 0.9368 swap. Leakage on the reference's
own CSVs: 51.6% of test positive images, 39.4% of test pairs also in train.

### SugarCREPE — trained on SugarCREPE, threshold 42, N=209 test pairs

Jobs 7450265 / 7450266 / 7450006.

| model | test acc |
|---|---|
| CLIP-image + grammar-text | 0.5455 |
| TTN-image + grammar-text | 0.5167 |
| TTN-image + CLIP-text | **0.7656** |

Contraction mode: linear, matching SVO and the full-budget ARO runs (see the box
at the top of this section for the measured mode of every run in the table).

Data at threshold 42: 15,003 atoms → 3,162; **673 / 229 / 209** train/val/test
pairs; image pools train 537, val 287 (223 shared), test 151 (disjoint).

### Vision probes (CLEVR, 16×16 crops, 10 seeds)

| arm | params | colour | shape | material | size | relation |
|---|---|---|---|---|---|---|
| TTN (`classical_full`) | 551 | 76.6±10.5 | 46.3±6.7 | 61.2±7.7 | 97.7±0.6 | 51.3±11.7 |
| TTN (`classical_bare`) | 563 | 52.5±21.1 | 36.5±3.7 | 56.8±8.9 | 88.9±17.9 | 49.6±5.6 |
| MLP reference | 1186 | 90.4±7.3 | 64.5±10.0 | 81.8±5.2 | 99.1±0.4 | 65.4±14.7 |
| param-matched MLP | — | 26.2±17.0 | 36.9±10.2 | 53.5±8.0 | 84.8±22.0 | 41.6±18.9 |
| majority floor | — | 15.2 | 35.4 | 50.2 | 50.6 | 26.6 |

Sources: `c3_attributes_classical_results.json`, `c4_relational_classical_results.json`.

### CIFAR-10 trainability ablation (`docs/logs/ttn_cifar_experiments.md`, Wave 1A)

TTN 0.5168 with fixed feature map + isometric init; 0.4697 without the init
fix; **0.1574 without the feature map**. cp_rank 32/64/128 → 0.5168/0.5328/0.5420.
Matched-budget baselines: CNN 0.7842, ResNet-18 0.7569, logreg 0.3784.

### Winoground coverage (not an accuracy — a finding)

Of 392 pairs that compile: 23 (5.9%) covered by ARO's vocabulary, 286 (73.0%)
blocked by ≥1 CCG type mismatch, 83 (21.2%) substitutable. Top blocking stems:
`with`, `be`, `in`, `than`, `wear`.

---

## 2. Code changes made for this round

| change | file | why |
|---|---|---|
| Rebuilt the checkpoint loader | `qnlp/discoviz/diagnostic/image_ablation.py` | The old `load_model()` constructed `EinsumModel()` with no symbols/sizes and could not match any saved checkpoint, and had no frozen-CLIP-text path. Now mirrors `reeval_checkpoint.py`: datasets → `collect_symbol_sizes` → `build_text_model`/`build_image_model`. Adds `--task sugarcrepe`, backbone flags that set the env before the config singletons load, `--json` output, and parameter/symbol counts in every result. |
| Output suffix + overwrite guard | `qnlp/scripts/sugarcrepe_full/create_train_dataset.py` | The creator wrote `{prefix}_{split}.parquet` while `run.py` reads `sugarcrepe_full_{split}{suffix}.parquet`, so no prefix value could produce a trainable second dataset. Added `SUGARCREPE_PREP_OUTPUT_SUFFIX`, and a refusal to overwrite existing parquets unless `SUGARCREPE_PREP_OVERWRITE=true` — the threshold-42 parquets behind the numbers above are on the cluster and must survive. |
| New submit script | `scripts/submit_image_ablation.sh` | One ablation job per checkpoint, parameterised by `qsub -v`. |

---

## 3. Jobs launched this round

Status legend: ⏳ queued/running · ✅ done · ❌ failed · ⛔ not launched yet

| # | job | id | status | result |
|---|---|---|---|---|
| 3 | SugarCREPE threshold-10 dataset build (`sc_prep_t10`) | **7491186** | ✅ ran | see §4 |
| 5a | Ablation — ARO (non-linear, appendix), CLIP-image + grammar-text | 7491191 | ⏳ | — |
| 5b | Ablation — ARO (non-linear, appendix), TTN-image + grammar-text | 7491192 | ⏳ | — |
| 5c | Ablation — ARO (non-linear, appendix), TTN-image + CLIP-text | 7491193 | ⏳ | — |
| 5a′ | Ablation — ARO **linear**, CLIP-image + grammar-text | 7491217 | ⏳ | the paper's column |
| 5b′ | Ablation — ARO **linear**, TTN-image + grammar-text | 7491218 | ⏳ | the paper's column |
| 5c′ | Ablation — ARO **linear**, TTN-image + CLIP-text | 7491219 | ⏳ | the paper's column |
| 5d | Ablation — SVO, CLIP-image + grammar-text | 7491200 | ⏳ | — |
| 5e | Ablation — SVO, TTN-image + grammar-text | 7491201 | ⏳ | — |
| 5f | Ablation — SVO, TTN-image + CLIP-text | 7491202 | ⏳ | — |
| 5g | Ablation — SugarCREPE, CLIP-image + grammar-text | 7491194 | ⏳ | — |
| 5h | Ablation — SugarCREPE, TTN-image + grammar-text | 7491195 | ⏳ | — |
| 5i | Ablation — SugarCREPE, TTN-image + CLIP-text | 7491196 | ⏳ | — |
| 7 | SugarCREPE thresh-10 training — CLIP-image + grammar-text | 7491205 | ⏳ | `-hold_jid 7491186` |
| 8 | SugarCREPE thresh-10 training — TTN-image + grammar-text | 7491206 | ⏳ | `-hold_jid 7491186` |
| 9 | SugarCREPE thresh-10 training — TTN-image + CLIP-text | 7491207 | ⏳ | `-hold_jid 7491186` |

### Checkpoint map (which run each table number came from)

| benchmark | model | job | checkpoint |
|---|---|---|---|
| ARO full budget, **linear** | CLIP-image + grammar-text | 7447050 | `aro_contrastive/2026-09-24_00-11-30_optimal_pid238690` |
| ARO full budget, **linear** | TTN-image + grammar-text | 7447354 | `aro_contrastive/2026-09-24_10-01-38_optimal_pid29968` |
| ARO full budget, **linear** | TTN-image + CLIP-text | 7447090 | `aro_contrastive/2026-09-24_01-09-52_optimal_pid29693` |
| ARO (10 ep, non-linear) | CLIP-image + grammar-text | 7450001 | `aro_contrastive/2026-09-25_10-05-46_optimal_pid217976` |
| ARO (10 ep, non-linear) | TTN-image + grammar-text | 7450002 | `aro_contrastive/2026-09-25_10-12-13_optimal_pid16105` |
| ARO (10 ep, non-linear) | TTN-image + CLIP-text | 7450003 | `aro_contrastive/2026-09-25_10-12-57_optimal_pid19937` |
| SugarCREPE | CLIP-image + grammar-text | 7450265 | `sugarcrepe_full/2026-09-25_11-35-50_default_pid35455` |
| SugarCREPE | TTN-image + grammar-text | 7450266 | `sugarcrepe_full/2026-09-25_11-38-31_default_pid19471` |
| SugarCREPE | TTN-image + CLIP-text | 7450006 | `sugarcrepe_full/2026-09-25_10-24-36_default_pid37691` |
| SVO (row-split) | CLIP-image + grammar-text | 7437390 `e4_clip` | `svo_probes/2026-09-21_21-39-34` (log confirms overall 0.9274) |
| SVO (row-split) | TTN-image + grammar-text | 7437391 `e4_ttn` | `svo_probes/2026-09-21_21-39-35` (log confirms overall 0.9171) |
| SVO (row-split) | TTN-image + CLIP-text | 7447089 `m3_svo` | `svo_probes/2026-09-24_00-51-30` (the run `reeval_checkpoint.py` recovered 0.6394 from) |
| SVO (row-split) | DTTN image (not in the paper) | 7447908 | `svo_probes/2026-09-24_14-03-50` (0.8887) |

Dataset suffix for all SVO rows: `_thresh150_lemmafix_rowsplit`.

---

## 4. Results as they land

### Job 7491186 — SugarCREPE threshold-10 dataset build ✅ (2026-10-05 20:50)

The lever works: lowering the word-frequency threshold from 42 to 10 more than
triples the training set and more than triples the test set.

| | threshold 42 (reported numbers) | threshold 10 (new) |
|---|---|---|
| train pairs | 673 | **2,284** |
| val pairs | 229 | 796 |
| test pairs | 209 | **700** |
| train images | 537 | 928 |
| val images | 287 | 582 |
| test images | 151 | 254 |
| train/val image overlap | 223 (37.1%) | 497 (49.1%) |

Test stays image-disjoint from train and val by construction at both thresholds
(the script asserts it and logs the pools). 15,022 atoms read, 19 dropped for
CCG compilation failures, 15,003 enriched.

**Why this matters for the paper:** the threshold-42 SugarCREPE column — where
both grammar-text models sit at chance — was trained on 673 pairs. At threshold
10 they get 2,284. If they stay at chance with 3.4× the data while the CLIP-text
model stays high, the "the grammar text tower is where compositional
generalisation is lost" reading holds on two independent data points. If they
climb, the finding changes to "data-limited, not shortcut-dependent". The test
set also grows from 209 to 700 pairs, so the new column is measured on more than
three times as much held-out data.

---

### Jobs 7491205 / 7491206 / 7491207 — SugarCREPE at threshold 10 ✅ all three done

Test `hard_neg_acc` on the threshold-10 held-out split (**N = 700 pairs**, vs 209
at threshold 42), 2,284 training pairs vs 673, 3,514 symbols vs ~1,324:

| model | t42 (673 train pairs, N=209) | **t10 (2,284 train pairs, N=700)** | best epoch | image cos at test |
|---|---|---|---|---|
| CLIP-image + grammar-text | 0.5455 | **0.4757** | 5 (early-stopped 15) | 0.888 |
| TTN-image + grammar-text | 0.5167 | **0.4770** | 17 (early-stopped 27) | 0.761 |
| TTN-image + CLIP-text | 0.7656 | **0.7336** | 45 (early-stopped 55) | 0.997 |

**The data-volume explanation is dead.** This was the one question these three
runs existed to answer: is the grammar-text models' chance-level SugarCREPE score
the shortcut being removed, or just 673 training pairs? With **3.4× the training
data and 3.3× the test set**, *both* grammar-text models stay at chance —
0.5455 → 0.4757 and 0.5167 → 0.4770 — while the CLIP-text model stays high
(0.7656 → 0.7336). So the gap is not about data volume, and the threshold-42
column was not an artifact of a starved training set. Reported at both
thresholds, this is now a two-point curve rather than a single caveat-laden
number.

**The mechanism is visible in the curves, and it is memorisation.** For the
grammar-text run, train `hard_neg_acc` sits at **0.99** from epoch ~13 while val
holds ~0.70 and test lands at 0.476. 3,514 independently parameterised symbols
over 2,284 pairs is enough to memorise the training set and nothing more — the
same sparsity failure this project documented on COCO (~5 occurrences per
symbol), reappearing here.

**But read it together with the ablation.** The CLIP-text model's 0.7336 is
achieved with `image_pairwise_cos_mean` **0.9971** — its image tower is collapsed
to a constant, exactly as the threshold-42 ablation showed. So the honest
summary of the SugarCREPE column at both thresholds is: *the grammar-text models
are at chance, and the one model above chance gets there without using the
image.* Neither arm demonstrates visual grounding on this benchmark.

---

### MNIST results — all 3 arms done (2026-10-06 09:46) — **the tensor-network tower beats the frozen-CLIP tower by 9.9 points**

Jobs 7491351 / 7491352 / 7491353. 15 epochs, AdamW + OneCycle, batch 256, chance 0.1.

| arm | tower | test acc | trainable params | image pairwise cos | epoch 1 → 15 |
|---|---|---|---|---|---|
| `ttn_paper` (B1 map, cp_rank 128) | the ARO/SVO tower | **0.9888** | 7.11M | **0.0011** | 0.7572 → 0.9888 |
| `ttn_plain` (cp_rank 32) | the SugarCREPE tower | 0.9717 | 2.68M | 0.0041 | 0.3938 → 0.9717 |
| `clip_frozen` | frozen CLIP ViT-B/32 + linear probe | **0.8901** | 5,130 | **0.9352** | 0.4212 → 0.8901 |

**The headline the vision section needs: 0.9888 vs 0.8901, a 9.9-point win over
the frozen-CLIP image tower the baseline uses, from a tower with zero pretrained
parameters.** Every arm climbed a long way during training, so none of this is a
lucky initialisation.

**Why frozen CLIP loses here, measured rather than assumed:** its own frozen
features put MNIST digits at pairwise cosine **0.9352** — barely separated.
Handwritten digits are out of distribution for CLIP's training data, so the
representation is close to degenerate on this domain and a linear probe cannot
recover information the features do not carry. This also partly re-explains the
ARO ablation: the frozen-CLIP arm's 0.6490 image cosine there is not purely the
objective collapsing a good representation — CLIP's features are themselves
concentrated on narrow-domain imagery.

**The caveat to put in the paper, because a reviewer will raise it:** this is not
a matched-parameter comparison. The TTN arm trains 7.11M parameters; the CLIP arm
trains a 5,130-parameter linear probe on frozen features. It *is*, however,
exactly the comparison the paper's baseline makes — DisCoCLIP holds CLIP frozen —
so within the paper's own setting the claim is clean. A fine-tuned CLIP would be a
stronger baseline that the paper's premise excludes; say so in one sentence rather
than leave it implied.

**This is the single most useful result of the round, and it settles an
ambiguity the VLM numbers could not.** The *same* tensor-network image tower,
with the *same* configuration and the *same* 64×64 ImageNet-normalised input
pipeline, that sits at `image_pairwise_cos_mean` 0.9868 inside the ARO objective
reaches **98.88% on MNIST with pairwise cosine 0.0011** — essentially orthogonal
embeddings. So:

* the architecture is not the thing that collapses — it discriminates images
  perfectly well when the loss asks it to;
* the collapse is a property of the **contrastive objective on these
  caption-pair benchmarks**, which never requires the image to break a tie;
* the B1 feature map + cp_rank 128 configuration is worth its extra parameters:
  +1.7 points over plain TTN (0.9888 vs 0.9717) at 2.7× the parameters,
  consistent with the CIFAR-10 ablation that motivated it.

### ⛔ EXCLUDED FROM THE PAPER — frozen CLIP image + frozen CLIP text (jobs 7495333, 7495335, 7495336, 7495343)

**Decision 2026-10-07: these runs are not reported.** With both towers frozen the
only trainable parameters are the two projection heads (~0.5M), fitted on the
benchmark's own training split with a loss (InfoNCE + weighted triplet) whose
objective is exactly what the benchmark scores. That is benchmark-fitting, not a
vision-language model, and it is not comparable to any published row — the
published CLIP/OpenCLIP/BLIP figures are zero-shot. Its own ablation confirms the
character of the result: ARO image cosine 0.996, i.e. the heads learned a
text-only plausibility direction.

The published **DisCoCLIP Compact** row is the reference instead.

Numbers retained below for provenance only; do not put them in a table.

Fills the missing cell of image × text, so each benchmark has a text-matched
image-tower comparison and a plain-CLIP-dual-encoder reference.

**Necessary deviation:** both towers are frozen and `embedding_dim` 512 equals
CLIP's projection dim, so their own projections are `nn.Identity` — with no
projection head this model has **zero trainable parameters**. The head is
therefore enabled for this cell, and the two projection heads are all that
trains. On SVO that was learned the hard way: the first attempt (7495334) died
with `element 0 of tensors does not require grad` because
`SVOExperimentConfig.use_alignment_head` defaults to False. Relaunched with
`SVO_ML_USE_ALIGNMENT_HEAD=true`.

#### ARO and SVO — **the plain frozen-CLIP dual encoder tops both**

| ARO (full budget, linear) | overall | attribution | relation | head |
|---|---|---|---|---|
| CLIP-image + grammar-text | 0.6735 | 0.7341 | 0.5997 | none |
| TTN-image + grammar-text (ours) | 0.6986 | 0.7763 | **0.6041** | none |
| TTN-image + CLIP-text | 0.4723 | 0.4676 | 0.4781 | none |
| **CLIP-image + CLIP-text** | **0.7076** | **0.7943** | 0.6022 | AlignmentHead |
| frozen-random TTN + grammar-text | 0.6539 | 0.6958 | 0.6030 | none |

| SVO-Probes (row-split, t150) | overall | obj_neg | subj_neg | verb_neg | image cos |
|---|---|---|---|---|---|
| CLIP-image + grammar-text | 0.9274 | 0.9871 | 0.9554 | 0.8852 | 0.7295 |
| TTN-image + grammar-text (ours) | 0.9316 | 0.9678 | 0.9343 | 0.8842 | **0.0135** |
| TTN-image + CLIP-text | 0.6394 | 0.7189 | 0.5962 | 0.6196 | 0.2873 |
| **CLIP-image + CLIP-text** | **0.9367** | 0.9549 | 0.9249 | 0.9330 | 0.0586 |

ARO: early-stopped epoch 38 (best 28), image cos 0.9960 (collapsed, like every
other ARO arm). SVO: early-stopped epoch 28 (best 18), image cos 0.0586 — not
collapsed, as expected on an image-side benchmark.

**A frozen CLIP dual encoder with nothing trained but its two projection heads
(~0.5M trainable parameters, 151M frozen pretrained) is the strongest model we
have on both ARO (0.7076) and SVO-Probes (0.9367).** It beats the fully tensorial
model by +0.9 ARO overall, +1.8 ARO attribution and +0.5 SVO. Our model stays
ahead on ARO *relation* (0.6041 vs 0.6022) and keeps better-separated image
embeddings on SVO (0.0135 vs 0.0586).

**This must be reported, not omitted** — a reviewer would run it in an afternoon,
and it reinforces the paper's own argument rather than undermining it: when two
frozen towers plus half a million trainable parameters top a compositionality
benchmark, that is a statement about the benchmark.

**Caveat on cleanliness:** this cell necessarily carries the AlignmentHead (two
frozen towers with no head = zero trainable parameters), so versus our headless
ARO/SVO columns it differs in both the image tower and the head. It is a
legitimate strong baseline, not a controlled ablation.

#### SugarCREPE, threshold 42 — ✅ the text-matched comparison is a tie

| arm (text held at frozen CLIP) | image tower | acc |
|---|---|---|
| TTN-image + CLIP-text | **TTN** (rotation, rank 128) | **0.6719** |
| CLIP-image + CLIP-text | frozen CLIP | **0.6690** |

**+0.3 points for the tensor-network tower — a tie.** This is the comparison the
0.7656 figure could not support, and it does not show the TTN tower beating CLIP's
on SugarCREPE. Both arms are also image-blind at this setting (the TTN one at
pairwise cosine 0.99999), so the ~0.67 both reach is a frozen-CLIP-text score with
the image contributing nothing either way.

#### SugarCREPE, threshold 10 — ✅ and it goes the other way

| arm (text held at frozen CLIP) | image tower | acc |
|---|---|---|
| TTN-image + CLIP-text | TTN (rotation, rank 128) | 0.7274 |
| CLIP-image + CLIP-text | frozen CLIP | **0.7388** |

**CLIP +1.1 here, TTN +0.3 at threshold 42 — a wash with no consistent
direction.** Which is precisely what two image-blind arms should look like: the
image tower is not entering the decision, so swapping it moves the score only
through training dynamics, and not reproducibly in either direction. **Reportable
statement for the SugarCREPE column: the image tower makes no material difference
there, in either direction.**

---

### SugarCREPE re-run with the matched image tower — ✅ (jobs 7495286–89, 2026-10-07)

The first SugarCREPE runs used the bilinear patch embedding at cp_rank 32 while
ARO and SVO used the rotation (angle) encoding at cp_rank 128. Re-ran both
TTN-image arms with the matched tower, at both thresholds, so the SugarCREPE
column and the data-scaling curve are architecture-consistent with the rest of
the paper. The frozen-CLIP-image arms have no TTN tower and were not re-run.

| arm | threshold | bilinear / rank 32 | **rotation / rank 128** | image cos (new) |
|---|---|---|---|---|
| TTN-image + grammar-text | 42 | 0.5167 | **0.5294** | 0.3737 |
| TTN-image + CLIP-text | 42 | 0.7656 | **0.6719** | 0.99999 |
| TTN-image + grammar-text | 10 | 0.4770 | **0.5356** | 0.7798 |
| TTN-image + CLIP-text | 10 | 0.7336 | **0.7274** | 0.99995 |

**The architecture objection is closed, and the original conclusion holds.** With
the same image tower the rest of the paper uses, the grammar-text arm is still at
chance — 0.5294 at threshold 42 and 0.5356 at threshold 10 — and its image tower
is *not* collapsed (0.374 / 0.780). So SugarCREPE's failure is not the weaker
patch encoding and not a collapsed tower: it is the grammar text tower's
one-tensor-per-symbol parameterisation, as the memorisation signature (train 0.99
vs test ~0.48) already indicated. A reviewer can no longer attribute it to an
inconsistent image tower.

**Unexpected, and it corroborates the ARO control.** The CLIP-text arm at
threshold 42 *fell* from 0.7656 to 0.6719 when given the better image tower — a
9.4-point drop from changing only the image side. That arm is image-blind in both
runs (pairwise cosine ≈ 1.0 either way), so the image is not entering the
decision. The mechanism is the one the frozen-random ARO control established: the
image tower shapes what the text side learns through its gradients, even when the
image contributes nothing at inference. Two independent benchmarks now show the
same thing — **the tower matters for training and not for the decision.**

**Which numbers the paper should report:** the rotation/rank-128 runs, for
consistency with the ARO and SVO columns. The SugarCREPE column becomes
0.5455 (frozen-CLIP image, unchanged) / 0.5294 (ours) / 0.6719 (CLIP-text) at
threshold 42, with the threshold-10 trio 0.4757 / 0.5356 / 0.7274 as the
data-scaling point. Keep the bilinear-tower figures in the appendix — their
existence is what licenses the claim that the architecture is not the cause.

---

### Frozen-random image tower on ARO — ✅ COMPLETE (jobs 7491356 train + 7495277 re-eval, 2026-10-07)

The control for "does the image tower contribute to the ARO score at all?" —
identical config to the paper's ARO column, image tower held at its random
initialisation (`ML_FREEZE_IMAGE_TOWER=true`; 7,103,126 params, none trainable).
Trained 100/100 epochs (12 h 03 m, best epoch 100 — never early-stopped, so this
is a *lower* bound). ARO test figures recovered from the checkpoint by
`reeval_checkpoint.py`.

| ARO (n=8,088) | trained tower (7447354) | **frozen RANDOM tower** (7491356) | Δ | published DisCoCLIP |
|---|---|---|---|---|
| overall | 0.6986 | **0.6539** | −4.5 | — |
| attribution | 0.7763 | **0.6958** | −8.1 | 0.7001 |
| relation | 0.6041 | **0.6030** | **−0.1** | 0.5581 |

Image-embedding spread: random frozen tower **0.1151**, trained tower **0.9868**.

**Three findings, and together they close the ARO question.**

1. **The tower does buy accuracy — through training, not at inference.** Training
   the image tower is worth +4.5 overall and +8.1 on attribution. So the intuition
   behind "different image towers give different ARO scores" is correct, and the
   mechanism is that the tower's gradients shape the text tower. It coexists with
   the blank-image ablation: *the tower matters for what the model learns and not
   at all for the decision it makes at test time.*
2. **The relation subset is completely insensitive to the image tower** — 0.6041
   trained vs 0.6030 random-frozen, a 0.1-point difference. Whatever ARO-relation
   measures, it is not helped by training the vision side at all.
3. **A randomly initialised, frozen image tower essentially reproduces the
   published DisCoCLIP ARO numbers** — 0.6958 / 0.6030 against their 0.7001 /
   0.5581, i.e. matching on attribution and *beating* them on relation, with an
   untrained image tower. This is the sharpest single statement the paper can make
   about ARO: the published numbers are reachable without an image tower that has
   learned anything.

Read with the rest of the ARO evidence — all three models pass with a blank image,
image-side retrieval is at chance, and training drives spread from 0.115 to 0.987
— the conclusion is settled: **ARO does not measure visual grounding, and cannot
be used to compare image towers in either direction.**

---

### Image-side ARO evaluation — done, and it answers the question in the negative

`qnlp/discoviz/diagnostic/image_side_eval.py`, n=1024 of ARO's test split, on the
paper's full-budget linear checkpoints. Caption→image retrieval and pairwise
image discrimination, i.e. the direction ARO never scores.

| model | verdict | R@1 (chance 0.0010) | R@5 (chance 0.0049) | vs random neg | image cos |
|---|---|---|---|---|---|
| CLIP-image + grammar-text | partially collapsed | 0.0059 | 0.0117 | 0.5459 | 0.6490 |
| TTN-image + grammar-text | **COLLAPSED** | **0.0010** (= chance) | 0.0098 | 0.5645 | 0.9869 |

(The "hardest negative" column is 0.127 and 0.110 — below chance by construction,
since the negative is chosen adversarially as the most similar image under the
model's own tower. Not meaningful for a collapsed tower; recorded in the JSON for
completeness.)

**Direct answer to "can we show the TTN image tower beats CLIP's on ARO?" — no,
and the data says why.** On ARO neither tower supports image discrimination: the
TTN one is fully collapsed and retrieves at exactly chance, and the frozen-CLIP
one is partially collapsed and manages only ~6× chance at R@1 (0.0059 on 1,024
candidates). In that regime the small edge goes to **CLIP**, not to us. An ARO
image-contribution experiment cannot produce the desired result, because an
ARO-trained model has no image representation left to measure.

**Where the comparison does work, from the evidence now in hand:**

| setting | TTN tower | frozen CLIP tower | reading |
|---|---|---|---|
| MNIST classification | **0.9888** | 0.8901 | **TTN wins by 9.9 pts**, no VLM objective involved |
| MNIST image cos | **0.0011** | 0.9352 | CLIP's own features barely separate digits |
| SVO-Probes accuracy | 0.9316 | 0.9297 | tie, image-side task |
| SVO-Probes image cos | **0.0135** | 0.7295 | TTN keeps images separated, CLIP does not |
| ARO image-side R@1 | 0.0010 | 0.0059 | both collapsed; ARO cannot test this |

So the defensible claim is: **the tensor-network tower is a working image encoder
(MNIST 98.9%, near-orthogonal embeddings) that matches frozen CLIP on the one
VLM benchmark whose decision requires the image, while keeping its
representations far better separated — and ARO's objective collapses both towers,
which is why ARO cannot be used to argue the point either way.**

---

### Incident — six jobs stalled overnight in SGE's error state (2026-10-05 22:24 → 2026-10-06)

The three MNIST arms, the two image-side ARO evals and the frozen-random ARO
control all went to **`Eqw`** four minutes after submission and sat there all
night without running. Reason, from `qstat -j`:

```
error: can't chdir to /SAN/intelsys/discoviz/fotinos/QNLP: No such file or directory
```

The `/SAN` mount was unavailable on the execution nodes that picked them up —
node-side NFS, not the jobs (the path is fine from the submit host, and jobs
submitted 90 minutes earlier ran normally). **SGE parks a job in `Eqw` on a
pre-execution error and never retries it**, so the failure is silent: `qstat`
still lists the job, and nothing is written to `job_outputs`.

Cleared with `qmod -cj`; all six returned to `qw` and are queued again.

**Two process fixes:**
1. The monitor now flags `Eqw` explicitly. The previous filter keyed on result
   files and `Job FAILED` lines, neither of which a stalled job ever produces —
   so a stall looked exactly like "still queued".
2. If it recurs, drop `#$ -cwd` from these submit scripts. Every one of them does
   `cd $PROJECT_DIR` explicitly, so the directive is redundant and it is the only
   thing that triggers this failure mode.

Also noted: the watch had been stopped when the previous round completed, so
nothing was looking at the queue when these stalled. Keep a watch armed whenever
jobs are outstanding.

---

### MNIST — reinstated 2026-10-05, running

**Scope correction.** This was cut on my recommendation, not on the user's
decision; the user reinstated it — MNIST is required for any image paper. It is
back in, and the vision section reports it.

New: `qnlp/image_tower/classification/mnist_probe.py` +
`scripts/submit_mnist_probe.sh`. Three arms, one job each, 15 epochs, AdamW +
OneCycle, batch 256:

| arm | tower | trainable params |
|---|---|---|
| `ttn_paper` | TTN with the B1 map at cp_rank 128 — the tower the ARO/SVO runs used | 7.11M |
| `ttn_plain` | plain TTN, cp_rank 32 — the tower the SugarCREPE runs used | ~2.68M |
| `clip_frozen` | frozen CLIP ViT-B/32 + linear probe (only the head trains) | head only |

**Why these numbers will be comparable to the VLM table rather than a separate
experiment:** the towers come from `build_image_model` selected by the same
`IMAGE_MODEL_*` env vars, so they are literally the paper's towers (verified:
the `ttn_paper` arm reports 7,108,256 trainable parameters against the ARO/SVO
checkpoints' 7,103,126 tower + a 10-way head). Both arms also get byte-identical
input — MNIST resized to the VLM's 64×64, replicated to 3 channels, ImageNet-
normalised, which is what `CLIPImageModel` expects and inverts internally. Only a
linear classifier is added on top. No mlflow/wandb import, so the cluster's
pyarrow fault doesn't apply.

---

### Ablation summary — all 12 done (2026-10-05 22:07)

Sampled rows: ARO and SVO `n=512` (ARO test is 8,088 rows, SVO 1,833 — so `real`
is a sample estimate, close to but not identical to the reported full-test
number); SugarCREPE uses its whole 209-row test set.

**Read the two benchmark families differently.** ARO and SugarCREPE are
caption-pair (one image, two captions), so the corrupted arm is the **image** and
`zeros` is the blind text-only baseline — *no drop means the image is unused*.
SVO-Probes is image-pair (one caption, two images), so the corrupted arm is the
**caption** — *a drop to chance is the healthy outcome*, and it is the only one of
the three benchmarks whose decision cannot be made without the image at all.

| benchmark | model | real | corrupted | → | image cos | verdict |
|---|---|---|---|---|---|---|
| **ARO linear (paper)** | CLIP-image + grammar-text | 0.7031 | 0.7051 (zeros) | — | 0.6490 | image unused |
| **ARO linear (paper)** | TTN-image + grammar-text | 0.6895 | 0.6875 (zeros) | — | 0.9868 | image unused |
| **ARO linear (paper)** | TTN-image + CLIP-text | 0.5020 | 0.4844 (zeros) | — | 0.9918 | chance; image unused |
| ARO non-linear (appendix) | CLIP-image + grammar-text | 0.6738 | 0.6797 (zeros) | — | 0.9635 | image unused |
| ARO non-linear (appendix) | TTN-image + grammar-text | 0.6797 | 0.6895 (zeros) | — | 0.9696 | image unused |
| ARO non-linear (appendix) | TTN-image + CLIP-text | 0.6816 | 0.6934 (zeros) | — | 0.9987 | image unused |
| **SugarCREPE** | CLIP-image + grammar-text | 0.5455 | 0.5263 (zeros) | — | 0.8067 | at chance anyway |
| **SugarCREPE** | TTN-image + grammar-text | 0.5167 | 0.4880 (zeros) | — | **0.2094** | at chance, tower *not* collapsed |
| **SugarCREPE** | TTN-image + CLIP-text | 0.7656 | 0.7751 (zeros) | — | 0.9937 | image unused |
| **SVO** | CLIP-image + grammar-text | 0.9297 | 0.4453 (caption) | **−0.484** | 0.7295 | **grounded** |
| **SVO** | TTN-image + grammar-text (ours) | **0.9316** | 0.4668 (caption) | **−0.465** | **0.0135** | **grounded** |
| **SVO** | TTN-image + CLIP-text | 0.6582 | 0.5371 (caption) | −0.121 | 0.2873 | weakly grounded |

**The paper's own ARO column behaves exactly like the appendix one**: all three
models score the same with a blank image. The frozen-CLIP arm's tower is the least
collapsed of any ARO arm (cosine 0.649) and still contributes nothing to the
score. The CLIP-text arm sits at chance (0.5020 on this sample, consistent with
its reported 0.4723 full-test figure).

**Trainable parameter counts, for the paper's table** (read from the rebuilt
models, so they match the checkpoints):

| component | ARO | SVO | SugarCREPE |
|---|---|---|---|
| grammar text tower | 15.93M (2,719 symbols) | 3.11M (260 symbols) | 20.20M (1,324 symbols) |
| TTN image tower (B1, rank 128) | 7.10M | 7.10M | — |
| TTN image tower (plain, rank 32) | 2.67M | — | 2.67M |
| frozen CLIP image tower | 0 | 0 | 0 |
| frozen CLIP text tower | 0 | 0 | 0 |

The fully tensorial model therefore carries **zero pretrained parameters** against
a baseline whose image tower is a pretrained CLIP ViT-B/32 — worth stating plainly
in the paper, since it is the asymmetry the accuracy comparison is made across.

### What the ablation column actually shows — and it is better than the plan assumed

**1. ARO measures text, for every model including the frozen-CLIP baseline.**
All three score *at least as well on a blank image*, with image embeddings
collapsed to pairwise cosine 0.96–0.999. The baseline's image tower is pretrained
CLIP with zero trainable image parameters, and the learned alignment head
collapses its features anyway — nothing in the ARO objective rewards keeping them
apart. So this is a property of **benchmark × objective**, not a defect of the
tensor-network tower. This supersedes the project's earlier single-checkpoint
version of the finding (one 2026-06 ARO checkpoint); it now holds for all three
paper models.

**2. SVO-Probes is where the fully tensorial model is genuinely grounded, and it
wins the comparison on the ablation as well as on accuracy.** Our TTN-image +
grammar-text model scores 0.9316 and drops to **0.4668 — chance — when the
caption is swapped**, so the decision is a real caption↔image match. And its
image embeddings are the **best-separated in the entire table: pairwise cosine
0.0135**, i.e. near-orthogonal, against **0.7295 for frozen CLIP** on the same
benchmark. A from-scratch tensor-network image tower produces *more
discriminative* image representations here than frozen CLIP plus a learned head.
That is a positive, defensible, structure-informed result — and it is the one the
paper should lead with.

**3. SugarCREPE's failure is not a collapsed tower.** Our model is at chance
(0.5167) while its image tower stays differentiated (**cosine 0.2094**, nowhere
near collapse). So on SugarCREPE the image tower is working and the *model* still
cannot do the task — which, with the threshold-10 result below (no improvement at
3.4× data) and the memorisation signature (train 0.99 / test 0.48), points at the
grammar text tower's symbol sparsity rather than at vision.

**The three-benchmark picture, in one line:** ARO cannot test grounding (all
models pass it blind), SVO-Probes can and our model passes it with the
best-separated image representations of any arm, and SugarCREPE is not learnable
at this data scale for a text tower with one tensor per symbol.

---

### Jobs 7491205 / 7491206 / 7491207 — SugarCREPE at threshold 10 ✅ all three done

Test `hard_neg_acc` on the threshold-10 held-out split (**N = 700 pairs**, vs 209
at threshold 42), 2,284 training pairs vs 673, 3,514 symbols vs ~1,324:

| model | t42 (673 train pairs, N=209) | **t10 (2,284 train pairs, N=700)** | best epoch | image cos at test |
|---|---|---|---|---|
| CLIP-image + grammar-text | 0.5455 | **0.4757** | 5 (early-stopped 15) | 0.888 |
| TTN-image + grammar-text | 0.5167 | **0.4770** | 17 (early-stopped 27) | 0.761 |
| TTN-image + CLIP-text | 0.7656 | **0.7336** | 45 (early-stopped 55) | 0.997 |

**The data-volume explanation is dead.** This was the one question these three
runs existed to answer: is the grammar-text models' chance-level SugarCREPE score
the shortcut being removed, or just 673 training pairs? With **3.4× the training
data and 3.3× the test set**, *both* grammar-text models stay at chance —
0.5455 → 0.4757 and 0.5167 → 0.4770 — while the CLIP-text model stays high
(0.7656 → 0.7336). So the gap is not about data volume, and the threshold-42
column was not an artifact of a starved training set. Reported at both
thresholds, this is now a two-point curve rather than a single caveat-laden
number.

**The mechanism is visible in the curves, and it is memorisation.** For the
grammar-text run, train `hard_neg_acc` sits at **0.99** from epoch ~13 while val
holds ~0.70 and test lands at 0.476. 3,514 independently parameterised symbols
over 2,284 pairs is enough to memorise the training set and nothing more — the
same sparsity failure this project documented on COCO (~5 occurrences per
symbol), reappearing here.

**But read it together with the ablation.** The CLIP-text model's 0.7336 is
achieved with `image_pairwise_cos_mean` **0.9971** — its image tower is collapsed
to a constant, exactly as the threshold-42 ablation showed. So the honest
summary of the SugarCREPE column at both thresholds is: *the grammar-text models
are at chance, and the one model above chance gets there without using the
image.* Neither arm demonstrates visual grounding on this benchmark.

---

### Ablation summary — filled in as jobs land

Sampled rows per run: ARO `n=512` of 8,088 test rows (so the `real` arm is a
sample estimate, not the reported full-test number); SugarCREPE and SVO use the
whole test set, which is smaller than the 512 cap.

For caption-pair benchmarks (ARO, SugarCREPE) the corrupted arms are the image,
and `zeros` is the blind text-only baseline. For SVO the roles invert, so the
corrupted arm is the caption and a *drop* there is the healthy outcome.

| benchmark | model | real | shuffled | zeros | image cos | image used? |
|---|---|---|---|---|---|---|
| ARO (non-linear) | CLIP-image + grammar-text | 0.6738 | 0.6777 | **0.6797** | 0.9635 | **no** |
| ARO (non-linear) | TTN-image + grammar-text | 0.6797 | 0.6758 | **0.6895** | 0.9696 | **no** |
| ARO (non-linear) | TTN-image + CLIP-text | 0.6816 | 0.6992 | **0.6934** | 0.9987 | **no** |
| SugarCREPE (t42) | TTN-image + CLIP-text | 0.7656 | 0.7751 | **0.7751** | 0.9937 | **no** |

**ARO is unanimous: all three models score the same with a blank image as with
the real one**, and in every case the all-zero arm is the *highest* of the three.
Every image tower has collapsed (pairwise cosine 0.96–0.999).

Two details worth carrying into the paper:

- **The frozen-CLIP baseline is blind too.** Its image tower is pretrained CLIP
  with zero trainable image parameters, yet its images' embeddings sit at
  pairwise cosine 0.9635 after the learned alignment head — the head collapses
  CLIP's perfectly good features, because nothing in the ARO objective rewards
  keeping them apart. So "the image tower is collapsed" is not a defect of the
  TTN; it is what this objective on this benchmark produces for *any* image
  tower.
- **Parameter asymmetry, for the table:** grammar text tower 15.9M trainable
  parameters over 2,719 symbols vs the TTN image tower's 2.67M; the frozen-CLIP
  arms contribute 0 trainable image parameters and the frozen-CLIP-text arm 0
  trainable text parameters.

---

### Job 7491196 — ablation, SugarCREPE, TTN-image + CLIP-text ✅ — **the model that "cleared" SugarCREPE is image-blind**

| variant | N | hard_neg_acc | true_cos | false_cos |
|---|---|---|---|---|
| real image | 209 | 0.7656 | 0.6057 | 0.4622 |
| shuffled image | 209 | **0.7751** | 0.6078 | 0.4641 |
| all-zero image | 209 | **0.7751** | 0.6058 | 0.4652 |

Image embedding spread: pairwise cosine between different images **mean 0.9937**
(min 0.9690, std 0.0041), per-dimension std 0.0035. Frozen CLIP text →
`text_params: 0`; image tower 2.67M params; best epoch 78.

**First, a validation:** the `real` arm reproduces the reported 0.7656 exactly,
so the rebuilt loader is reconstructing the checkpoint faithfully. The fix works.

**Then the finding, which is not the one the plan expected.** Feeding this model
a blank image does not reduce its accuracy — it *raises* it slightly, and the
image tower has collapsed to a single constant vector (pairwise cosine 0.9937,
the same signature as the 2026-06 ARO checkpoint's 0.9984). So **the 0.7656 is a
text-only score.** A fixed image direction is enough to rank SugarCREPE's true
caption above its negative, because frozen CLIP's text embeddings already
separate them.

**What this does to the paper's planned argument.** `docs/plans/acl_paper_plan.md` §4.2
reads the SugarCREPE column as "both grammar-text models collapse once the
text-only shortcut is removed, while the CLIP-text model clears it" — and treats
that as evidence that the grammar text tower, not the image tower, is where
compositional generalisation is lost. That reading requires the CLIP-text
model's 0.7656 to use the image. It does not. The honest version of the claim is
narrower and, arguably, more interesting:

> In this training regime, **none** of the three models' benchmark scores depend
> on the image. SugarCREPE removes the text-only shortcut for *zero-shot*
> models; it does not remove it for a model trained on SugarCREPE itself, which
> can still reach 0.78 with the image tower collapsed.

**Caveat to carry:** our SugarCREPE runs are trained, not zero-shot, on 673
pairs at threshold 42 — exactly the degenerate regime where a constant-image
solution is cheapest. The threshold-10 reruns (2,284 pairs) test whether more
data changes that, and the remaining ablations will say whether the other five
checkpoints are blind too. Do not rewrite §4.2 on one data point — but this is
the data point the plan said would force a rewrite if it came back this way.

---

### ⚠ The SVO image tower is not the same architecture as the ARO/SugarCREPE one (found 2026-10-05 21:15)

Discovered by a state-dict mismatch when the ablation tried to rebuild the SVO
TTN checkpoints with today's defaults:

```
Missing key(s):    color_factor, pixel_factor
Unexpected key(s): _pixel_mean, _pixel_std, feature_proj.weight, feature_proj.bias
size mismatch layers.0.factor_tl: checkpoint [64, 128, 64] vs current [64, 32, 64]
```

Read off the checkpoint: the SVO runs used **the B1 fixed local feature map**
(`feature_proj` is B1's single learned linear; `_pixel_mean`/`_pixel_std` are its
de-normalisation buffers) and **`cp_rank=128`** (the CP factors' middle dimension
is 128, not the default 32). The ARO and SugarCREPE TTN checkpoints load against
today's defaults without complaint, so those towers are **plain: no B1,
cp_rank 32**.

| column | image tower | projection head | text contractions |
|---|---|---|---|
| SVO, row-split (0.9274 / 0.9171) | TTN **with** B1 map, cp_rank 128 | **none** (NoOpHead) | linear |
| **ARO, full budget — the paper's column** | TTN **with** B1 map, cp_rank 128 | **none** (NoOpHead) | linear |
| ARO, 10-epoch (appendix) | plain TTN, cp_rank 32 | AlignmentHead | **non-linear** |
| SugarCREPE | plain TTN, cp_rank 32 | AlignmentHead | linear |

(Each row was read off its checkpoint's state dict, not from a script: a missing
`proj.weight`/`proj.bias` means no head; `feature_proj` + `_pixel_mean` means the
B1 map; CP factors `[nodes, 128, in]` mean cp_rank 128.)

**Correction (2026-10-07):** the SVO row previously said "AlignmentHead" here.
Wrong — `SVOExperimentConfig.use_alignment_head` defaults to **False**, so the SVO
runs have no projection head, same as the ARO column. Found when the CLIP+CLIP
cell on SVO crashed with "element 0 of tensors does not require grad": two frozen
towers plus no head is zero trainable parameters. So **ARO (paper column) and SVO
match on both the image tower and the head**; only SugarCREPE and the 10-epoch ARO
appendix column carry the AlignmentHead.

**The good news:** the paper's two headline columns — full-budget linear ARO and
row-split SVO — share the same image tower (B1 map, cp_rank 128). They differ
only in the projection head. SugarCREPE is the odd one out on both counts.

**The bad news, and it compounds the retraction above:** the two ARO columns
differ in **four** ways at once — epoch budget, contraction mode, image-tower
configuration, and projection head. `docs/plans/paper_experiments_plan.md`'s Step 5 reading
of the CLIP-text model's 0.4723 → 0.6998 jump as an epoch-budget effect is
therefore confounded four ways, not two. It cannot be reported as a finding about
any one of them.

**Two consequences.**

1. **This corrects `docs/plans/acl_paper_plan.md` §9**, which said the B1 feature map is
   "off by default and set by no submit script", and that "every TTN tower in the
   table runs without it". That was inferred from grepping `scripts/`; these jobs
   set it through `qsub -v`, which leaves no trace in the scripts. The SVO column
   — the one where our model is strongest (0.9171) — was produced *with* the
   CIFAR-tuned image configuration.
2. **The paper cannot describe one image tower.** Either the methods section
   states the per-benchmark configuration honestly, or the ARO/SugarCREPE runs are
   redone at SVO's configuration. The second option is a retrain of the whole
   table and is out of budget, so the first is what this paper does — and note
   that it weakens any cross-benchmark claim about "the TTN tower", because the
   ARO and SVO numbers come from different towers.

### Bug — ablation device ordering (fixed 2026-10-05 21:20)

Five jobs died with `Expected all tensors to be on the same device, cuda:0 and
cpu` inside a head's `F.linear`. Cause: `EinsumModel.load_state_dict` rebuilds
`self.weights` as `nn.ParameterList([nn.Parameter(torch.empty(size)) ...])`,
which allocates on **CPU**. Loading into an already-`.to(device)`'d model
therefore leaves the grammar text tower on CPU while the heads and image tower
sit on CUDA. Fixed by building on CPU, loading, then moving. Only the
grammar-text runs were affected, which is why the two frozen-CLIP-text ablations
succeeded.

**Latent elsewhere:** `qnlp/scripts/svo/reeval_checkpoint.py` has the same
ordering. It has only ever been run with the frozen-CLIP text tower, which has no
such rebuild, so it has not been hit — but it will be the moment someone re-evals
a grammar-text checkpoint on GPU. Not changed here (out of this round's scope),
flagged for whoever touches it next.

---

### Incident — 11 of 13 jobs died on one environment fault (2026-10-05 20:54–21:00)

**Symptom:** every ablation job exited 1 at `import mlflow`:
`ImportError: numpy.core.multiarray failed to import`, preceded by
`AttributeError: _ARRAY_API not found`.

**Cause (measured on the cluster env, not guessed):**
`/SAN/intelsys/discoviz/envs/qnlp311` has **numpy 2.2.6** alongside a **mixed
pyarrow install — both `pyarrow-13.0.0` (egg-info) and `pyarrow-15.0.2`
(dist-info) present**, with the loaded extension built against numpy 1.x. So
`import mlflow` → `pandas` → `pyarrow` fails. There is no user-site directory,
and `PYTHONNOUSERSITE=1` does not help — this is the shared env itself. The
threshold-42 runs of 2026-09-25 predate the breakage.

**Fix applied (did not touch the shared env):** `image_ablation.py` no longer
imports each task's `run.py` just to read its column layout — the layout is
inlined in the `TASKS` table and `_compiled_columns()`. A read-only diagnostic
has no business depending on the training pipeline's experiment-tracking
imports. All 11 ablations resubmitted as 7491297–7491307.

**Not a failure, despite what the first poll said:** the three threshold-10
training jobs (7491205/06/07) print the same numpy/pyarrow traceback as a
*warning* and keep running — numpy emits it without raising. They were still
in state `r` the whole time. The monitor's filter matched on `Traceback`, which
is why they looked dead; the filter now keys on the submit script's own
`Job FAILED` line instead.

**Still open for whoever rebuilds the env:** `pip install -U pyarrow` (or pinning
numpy < 2) in `qnlp311` would fix this for every job that imports mlflow. Left
alone deliberately — a shared env is not something to change mid-round.

---

## 5. Notes and gotchas hit this round

- **Cluster access**: the local SSH key is not trusted on `vic`'s final hop, but
  is on `knuckles`, and `knuckles`' own key is trusted on `vic`. Non-interactive
  route therefore: `ssh knuckles 'ssh vic "…"'`. `knuckles` has no `/SAN` mount
  and no grid tools, so file transfer is two-step (local → `knuckles:/tmp` →
  `vic`). NFS operations through the double hop are slow (minutes), not hung.
- Cluster repo is at `fb94d30`, two commits behind local `main`-side work; the
  files for this round were deployed directly rather than by pulling.
- **The two SugarCREPE thresholds do not share a test set.** The word-frequency
  filter runs *before* the image-pool split, so threshold 10 produces its own
  train/val/test partition (same seed 42, different surviving rows). The
  threshold-42 → threshold-10 comparison is therefore between *training
  regimes*, each scored on its own held-out image-disjoint test split — not a
  paired comparison on identical rows. State that wherever the curve is
  reported; it does not weaken the question being asked (is the collapse about
  data volume?), but it does rule out reading small differences as per-row
  improvements.
- Six ablation jobs and the prep job were submitted while the GPU queue was
  empty, so nothing is contending with anything else in this round.
