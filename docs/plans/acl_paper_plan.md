# ACL short paper (5 pages) — project plan

**Working title:** *Structure-Informed Vision–Language Models with Tensor Networks*

**Status:** plan drafted 2026-10-05. Classical only — no quantum content anywhere
in this paper. All numbers below are traced to a source file in this repo; the
ones that are not yet traceable are listed in §7 as blockers.

---

## 1. The claim (supervisor's framing, made concrete)

**Main line:** we advocate *structure-informed* VLMs, and argue tensor networks
are the right tool for building them. Concretely: a VLM in which **both** towers
are tensor networks — a DisCoCat text tower whose contraction follows the CCG
parse, and a TTN image tower whose contraction follows a spatial quadtree — is
trainable from scratch and is competitive with DisCoCLIP, which only tensorises
the text side and leans on frozen CLIP for vision.

Three sentences the paper has to earn:

1. **Structure can be put on both sides.** DisCoCLIP tensorises grammar; we
   tensorise grammar *and* spatial composition, and the resulting model has no
   pretrained vision component at all.
2. **It does not cost accuracy on the benchmark DisCoCLIP was built for.**
   Replacing frozen CLIP with a from-scratch TTN *improves* ARO
   (0.6986 vs 0.6735 overall) and is within ~1 point on SVO-Probes
   (0.9171 vs 0.9274).
3. **The honest part, which is also the interesting part.** Once the text-only
   shortcut is removed (SugarCREPE), the DisCoCat text tower is the component
   that fails, not the TTN image tower — the TTN + CLIP-text model is the only
   one above chance (0.7656). The structure that helps and the structure that
   hurts are separable, and we can say which is which.

Sentence 3 is what makes this a paper rather than a leaderboard row. The
supervisor's "we do better than DisCoCLIP" is the headline; the
no-clear-winner table is the contribution, framed as *a decomposition of where
tensor-network structure pays off*.

**Non-goal, stated explicitly in the paper:** beating CLIP-scale vision–language
models. Every model here trains on ≤ 37k pairs with ≤ ~2M text-tower parameters.
The comparison is within the structured-model family.

---

## 2. Positioning / related work (≤ 0.5 page)

- **DisCoCat & lambeq** — grammar-driven tensor contraction for text.
- **DisCoCLIP** — the direct baseline; tensorised text tower, frozen CLIP image
  tower. Our the CLIP-image baseline is a reimplementation of it.
- **Tensor-network image models** — Stoudenmire & Schwab MPS classifiers and TTN
  successors; the fixed local feature map ("state preparation") is the key
  ingredient and we cite it as such, since it is the single change that made our
  image tower trainable at all (B1, §3).
- **Compositionality benchmarks and their shortcuts** — ARO, SVO-Probes,
  Winoground, and SugarCREPE's critique of ARO. The SugarCREPE line is load-
  bearing for our discussion, not decoration.

---

## 3. Section 1 of the paper — Vision: is a TTN a usable perception module? (~1 page)

**Purpose in the argument:** establish that the image tower sees, binds
attributes and resolves relations *before* it is asked to do anything
multimodal. Also sets the resolution of record (16×16) that the VLM uses.

**What exists in the repo, verified:**

| probe | source | numbers |
|---|---|---|
| CLEVR attributes, 16×16 crops, 10 seeds | `qnlp/.../quantum/results/c3_attributes_classical_results.json` | TTN (`classical_full`, 551 params): colour 76.6±10.5, shape 46.3±6.7, material 61.2±7.7, size 97.7±0.6. Narrow TTN (`classical_bare`, 563): 52.5 / 36.5 / 56.8 / 88.9. MLP reference (1186): 90.4 / 64.5 / 81.8 / 99.1. Majority floors: 15.2 / 35.4 / 50.2 / 50.6 |
| CLEVR relations (left/right/front/behind), 16×16, 10 seeds | `c4_relational_classical_results.json` | TTN `classical_full` 51.3±11.7, `classical_bare` 49.6±5.6, MLP reference 65.4±14.7, param-matched MLP 41.6±18.9. Floor 26.6 |
| Resolution choice | `clevr/README.md` (C1) | 16×16 and 32×32 statistically tied on all four heads → 16×16 adopted |
| CIFAR-10 ablation (the trainability story) | `docs/logs/ttn_cifar_experiments.md` Wave 1A | TTN 0.5168 (fixed feature map + isometric init), 0.4697 without init fix, **0.1574 without the feature map**; cp_rank 32→64→128: 0.5168→0.5328→0.5420. Baselines at matched budget: CNN 0.7842, ResNet-18 0.7569, logreg 0.3784 |

**The story this section tells (and it is a better story than "TTN is good at
vision"):** a multilinear TTN is only trainable at all once a *fixed local
feature map* is applied before the network — the single largest effect in the
whole ablation grid (+0.359 on CIFAR-10). With it, the tower clears every
majority floor on CLEVR attributes at ~550 parameters, and sits between the
param-matched MLP and the larger MLP reference. It does **not** reach CNN
parity on real photos, and we say so in one sentence rather than hiding it.

**Relational is the weak cell** (51.3 vs floor 26.6 vs MLP 65.4): above floor,
clearly below the MLP. Report it as measured and let it motivate §4's question
of where relational composition actually has to live.

### Deltas from your outline

- **MNIST:** there are **no MNIST results in this repo** (no MNIST experiment
  script, no results file). Either drop MNIST from the outline or run it — it is
  the cheapest possible run and gives the "perception" rung a number everyone
  recognises. See §7-B1.
- **Synthetic shapes:** the shapes results on record are from the *quantum*
  track (`docs/legacy/llm/research_log.md`), so they cannot be used in a classical-only
  paper as-is. A classical TTN arm on `qnlp/utils/data/synthetic_shapes.py` is a
  few minutes of compute. See §7-B2.
- **Suggested rung order for 5 pages:** shapes (binding) → CLEVR attributes →
  CLEVR relations, with CIFAR-10 as a one-line scope statement. Three rungs plus
  one caveat is all a page will hold.

---

## 4. Section 2 of the paper — VLM: the three models (~1.5 pages)

### The models

| short name | image tower | text tower |
|---|---|---|
| **CLIP-image + grammar-text** (our DisCoCLIP reimplementation) | frozen CLIP ViT-B/32 | DisCoCat/TTN |
| **TTN-image + grammar-text** (ours) | TTN, from scratch | DisCoCat/TTN |
| **TTN-image + CLIP-text** (image-tower control) | TTN, from scratch | frozen CLIP text |

The CLIP-image and CLIP-text models are mirrors: the CLIP-image baseline tests the text tower against a strong image encoder,
the CLIP-text model tests the image tower against a strong text encoder. Say that explicitly —
it is what licenses the decomposition in §4.2.

### 4.1 The main table

Your table, with provenance. All SVO numbers are under the reference's row-split
protocol (D1); ARO is Step 1's full-budget config; SugarCREPE is trained on
SugarCREPE (not zero-shot).

| model | ARO attr | ARO rel | SVO all | SVO subj | SVO verb | SVO obj | SVO-Swap | SugarCREPE |
|---|---|---|---|---|---|---|---|---|
| DisCoCLIP (published) | 0.7001 | 0.5581 | 0.8355 | 0.8074 | 0.8242 | 0.8779 | 0.9368 | 0.5455* |
| **TTN-image + grammar-text (ours)** | **0.7763** | **0.6041** | 0.9171 | 0.9343 | 0.8842 | 0.9678 | 0.8889 | 0.5167 |
| TTN-image + CLIP-text | 0.7778 | 0.6049 | 0.6394 | 0.5962 | 0.6196 | 0.7189 | 0.4127 | **0.7656** |

Sources: `docs/plans/paper_experiments_plan.md` Step 1 table (ARO/SVO) and Step 4 table
(SugarCREPE, N=209 test pairs, jobs 7450265/7450266/7450006).

⚠ **Two labelling fixes before this table goes in the paper:**

1. **Row 1 mixes two things.** The ARO/SVO figures in row 1 are the *published*
   DisCoCLIP numbers; the 0.5455 SugarCREPE figure is **our the CLIP-image baseline run**, since
   DisCoCLIP never reported SugarCREPE. Split into two rows ("DisCoCLIP
   (published)" and "the CLIP-image + grammar-text baseline, ours") or mark the cell.
2. **the TTN-image + CLIP-text model's ARO numbers in your table (0.7778 / 0.6049) are the 10-epoch rerun,
   not the Step 1 run.** Step 1's full-budget the CLIP-text model ARO is 0.4676 / 0.4781. Mixing
   budgets inside one column is the one thing a reviewer will catch instantly.
   Either report all three models at 10 epochs (the CLIP-image baseline 0.7373/0.5910, the TTN-image + grammar-text model
   0.7420/0.5995, the CLIP-text model 0.7778/0.6049 — `docs/plans/paper_experiments_plan.md` Step 5) or all
   three at full budget (the CLIP-image baseline 0.7341/0.5997, our model 0.7763/0.6041, the CLIP-text model 0.4676/0.4781).
   **Recommendation (revised 2026-10-05 — report the FULL-BUDGET column):** the
   10-epoch runs were measured to be the only three runs in the whole table that
   used **non-linear contractions** (the flag was never set, so ARO's config
   default of `True` applied; the full-budget ARO runs, all SVO runs and all
   SugarCREPE runs log linear). Since this paper is linear-only, epoch matching
   is the weaker constraint: reporting the 10-epoch column would make ARO the one
   column whose architecture differs from the model the paper describes. So the
   main table takes the full-budget linear numbers (0.7341/0.5997,
   0.7763/0.6041, 0.4676/0.4781) and the 10-epoch column goes to the appendix,
   labelled as non-linear. Details and evidence: `docs/logs/acl_results_log.md` §1.

   **This also retracts a Step 5 finding.** `docs/plans/paper_experiments_plan.md` reads the
   CLIP-text model's ARO jump (0.4723 → 0.6998) as evidence that it overfits past
   its optimum over 100 epochs. Those two runs differ in **both** epoch budget
   and contraction mode, so the jump is not attributable to the budget — the
   epoch-budget hypothesis was never actually tested. Do not report it as an
   epoch-budget finding.

### 4.2 The reading of the table — this is the paper's core paragraph

There is no row that wins everywhere, and the pattern of who wins where is
exactly interpretable:

- **ARO:** our model ≥ the CLIP-image + grammar-text baseline. A from-scratch TTN image tower matches or beats frozen CLIP.
- **SVO-Probes:** the CLIP-image baseline ≈ our model (0.9274 vs 0.9171), the CLIP-text model far behind. Both tensorised-
  text models work; the frozen text tower does not.
- **SugarCREPE:** the CLIP-image baseline and our model collapse to chance (0.5455, 0.5167); the CLIP-text model clears it
  (0.7656). The common factor in the two failures is the **DisCoCat text
  tower**, not the image tower.

- **The unifying explanation, which we can support with our own measurement:**
  ARO is largely passable blind. `qnlp/discoviz/diagnostic/image_ablation.py`
  shows an ARO checkpoint scores identically on real / shuffled / **all-zero**
  images (0.7168 / 0.7129 / 0.7168), with mean pairwise cosine between distinct
  image embeddings of 0.9984 — the image tower has collapsed to a constant and
  the ARO score is a text-only caption-plausibility classifier. SugarCREPE is
  built to remove that shortcut. So the two benchmarks disagree *because* they
  measure different things, and our SugarCREPE result is the first direct
  evidence in this project that the DisCoCat tower's ARO performance leans on
  the shortcut.

That paragraph is the paper. It converts "no clear winner" into a claim:
**tensor-network structure on the image side transfers; the grammar-driven text
tower as currently trained is where the compositional generalisation is lost.**
That is a result about structure-informed modelling, which is the thesis the
supervisor asked for, and it is more defensible than a bare win over DisCoCLIP.

### 4.3 Caveats the paper states in its own voice (not in response to a reviewer)

- **SVO leakage.** Reported under the reference's row-split protocol so our
  numbers are comparable to theirs; measured on their released CSVs, 51.6% of
  test positive images and 39.4% of test (caption, positive-image) pairs also
  occur in training. One sentence, in the results section, not buried.
- **the CLIP-image baseline overshoots published DisCoCLIP** (+9.2 SVO, +3.4/+4.2 ARO). Investigated:
  hyperparameters match, row redundancy matches (3.46 vs 3.33 rows per pair);
  their split's measured overlap is ~2× lower than ours and is not reproducible
  by any standard splitter. Two honest options:
  (a) report the CLIP-image baseline as "our reimplementation, stronger than published, used as the
  baseline" and cite both; or
  (b) use E1 — our code on their exact released CSVs, **0.8203 vs their
  0.8355** — as the calibration point, which is the cleanest sentence available
  ("on the reference's own splits our implementation reproduces their number to
  within 1.5 points"). **Recommendation: do both — (b) as a one-line
  calibration, (a) as the table.**
- **SugarCREPE is trained, not zero-shot** → not comparable to published
  SugarCREPE numbers. Only the the CLIP-image + grammar-text baseline/the TTN-image + grammar-text model/the CLIP-text model comparison is claimed.
- **Aggregate SugarCREPE only** (no per-subset breakdown): the ingested HF
  mirror carries no subset column.

### 4.4 COCO — keep it out of the main paper

Your outline floats the COCO observation ("better on SugarCREPE when trained on
COCO than when trained on SugarCREPE"). **I could not verify this number
anywhere in the repo.** The only COCO→SugarCREPE figure on record is
`docs/logs/coco_experiments.md` exp. 11: swap_obj **0.4805** — chance, from a run that
early-stopped at epoch 2 and was logged as a failure. Against SugarCREPE-trained
the CLIP-image + grammar-text baseline/our model (0.5455 / 0.5167, both ~chance) that comparison would be chance-vs-chance,
which cannot carry a claim. Either produce the checkpoint and the eval log that
supports it (§7-A3) or leave COCO out; at 5 pages it is the easiest cut, and
`docs/plans/paper_experiments_plan.md` D4 already scopes COCO to a separate paper.

### 4.5 Winoground — a finding, not a results column

Report it as a **coverage analysis**, which is the honest and more interesting
framing, and it costs three sentences:

- Measured at the (word, CCG-type) level, of 392 Winoground pairs that compile:
  **23 (5.9%) covered by ARO's vocabulary**, 286 (73.0%) blocked by at least one
  type mismatch, 83 (21.2%) substitutable. (`qnlp/scripts/winoground/coverage_analysis.py`)
- The top blockers are `with`, `be`, `in`, `than`, `wear` — copulas,
  prepositions, comparatives. **Grammatical constructions absent from ARO's
  caption distribution, not missing content words.** This matches the figure in
  your outline (12/400 out of the box, ~30 with substitutions) and explains it.
- This limitation applies to **DisCoCLIP identically** — same text-encoder
  family, same training data. It is a property of training a closed-vocabulary,
  type-indexed grammatical encoder on a narrow caption distribution, and it is
  a genuine finding about the approach that the field should know.

Do **not** report a Winoground accuracy. At n≈23–30 the paper would be claiming
something it cannot support, and the coverage number is the stronger result.

---

## 5. Page budget (ACL short: 5 pages + unlimited refs)

| § | content | pages |
|---|---|---|
| 1 | Intro + contributions (3 bullets from §1) | 0.6 |
| 2 | Related work | 0.4 |
| 3 | Model: DisCoCat text tower, TTN image tower, contrastive objective, 1 figure | 0.9 |
| 4 | Vision probes (§3 above), 1 table | 0.8 |
| 5 | VLM experiments: main table + the §4.2 paragraph + ablation evidence | 1.4 |
| 6 | Discussion: shortcut/benchmark finding, Winoground coverage, limitations | 0.7 |
| 7 | Conclusion | 0.2 |

**Figures/tables — 1 figure, 3 tables, no more.** Figure 1: the two contraction
trees side by side (CCG parse ↔ spatial quadtree) with the contrastive head.
That single figure carries "structure-informed" better than any prose; it needs
drawing (§7-B3). Tables: vision probes, main VLM table, image-ablation
real/shuffled/zeroed.

---

## 6. Risks a reviewer will raise, and the prepared answer

| risk | answer |
|---|---|
| "our model beats the CLIP-image baseline on ARO but ARO is known broken" | We say so ourselves and supply our own ablation proving it on our model; that is why SugarCREPE is in the paper. |
| "Your baseline beats the paper it reproduces" | E1 calibration on their exact CSVs (0.8203 vs 0.8355) + the measured-overlap analysis. |
| "SVO splits leak" | Stated in-text with measured percentages; the reference's protocol is used precisely for comparability. |
| "SugarCREPE N=209 and you trained on it" | Both stated; claim restricted to the CLIP-image + grammar-text baseline-vs-the TTN-image + grammar-text model-vs-the TTN-image + CLIP-text model. Per the project's standing rule, **do not** explain away any result by appeal to sample or seed count. |
| "No Winoground number" | Deliberate — the coverage analysis is reported instead, and it applies to DisCoCLIP too. |
| "Why no comparison to CLIP-scale models" | Scope stated in §1; our models see ≤ 37k pairs. |

---

## 7. Work remaining before submission

### A. Must-have (the paper is wrong or incomplete without these)

1. **Fix the main table's budget consistency** (§4.1 item 2). Desk work, no
   compute: choose the 10-epoch column, re-pull all nine ARO cells from
   `docs/plans/paper_experiments_plan.md` Step 5, move the full-budget column + the CLIP-text model anomaly
   to the appendix.
2. **Pull the SugarCREPE / ARO / SVO numbers out of the markdown logs into one
   machine-checked results file** (CSV or JSON keyed by job id), so the paper's
   table and the repo agree and every cell has a job id. Several numbers in the
   logs are now one-of-two-budgets; a single source of truth removes that class
   of error entirely.
3. **COCO claim: verify or cut** (§4.4). Find the checkpoint + eval log, or cut.
4. **Parameter and symbol counts for every row** of the main table (text-tower
   symbols, text params, image params, total trainable). Already a stated
   reporting requirement; reviewers of a tensor-network paper will want it, and
   it is where our model looks best (no pretrained vision weights at all).

### B. Should-have (cheap, materially strengthens the paper)

1. **MNIST — reinstated and running** (3 arms; see `docs/logs/acl_results_log.md`). The
   synthetic-shapes rung stays out (its numbers are quantum-track).
2. **Methods footnote on contractions** (§9-D1) — the SugarCREPE runs for the two
   grammar-text models used linear contractions while their ARO/SVO numbers did
   not. Disclose in one sentence; non-linear contractions are out of scope.
3. **Figure 1** (the two contraction trees). Nothing in `figures/` serves this;
   the existing figures are all CLEVR/quantum diagnostics.
4. **Fix `image_ablation.py` so it can run against the current checkpoints** —
   `load_model()` rebuilds `EinsumModel` with no symbols/sizes and cannot match
   a saved checkpoint, and it does not handle `text_backbone=clip`. Fix by
   rebuilding the symbol list via `collect_symbol_sizes`, mirroring
   `reeval_checkpoint.py`. This upgrades §4.2's key evidence from "measured on a
   2026-06 ARO checkpoint" to "measured on every model in the table", which is
   worth more than any new training run on this list.

### C. Explicitly out of scope for this paper

Quantum towers (separate line of work, closed 2026-07-27); DTTN (abandoned —
trails plain TTN 0.8887 vs 0.9171 under the protocol-matched comparison); COCO
retrieval (D4); Winoground accuracy; per-subset SugarCREPE; the overlap-matched
SVO split (undershoots, construction makes the task harder than the reference's;
see Step 5 — do not report it as a results column).

---

## 8. Suggested order of work

1. A1 + A2 (results file + table consistency) — unblocks writing.
2. Draft §3 (model) and §5 (VLM results) around the fixed table.
3. B4 (ablation script fix) in parallel; it feeds §4.2 and §6.
4. §4 (vision) drafted from the existing CLEVR/CIFAR numbers; A4 counts folded in.
5. (nothing — the MNIST/shapes runs are dropped; see §9.)
6. B3 (figure), then §1/§2/§6/§7.
7. A3 (COCO) decided at the latest point where it can still be cut cleanly.

---

## 9. The final experiment budget — four runs and one eval pass

Constraints this list is built under: **no non-linear contractions anywhere in
this paper**, no COCO, and only a handful of runs before writing starts.

That second constraint rules out a whole category: **any experiment that
*improves* a model invalidates the table.** A change that lifts SVO would have
to be propagated across ARO, SVO and SugarCREPE for all three models to keep
the columns comparable — six or more runs, not a handful. So every item below
either (a) costs no training, (b) adds a point to a column without changing the
model of record, or (c) is a self-contained ablation row that stands on its own
whichever way it lands.

Naming: **CLIP-image** = frozen CLIP image tower + grammar text tower (the
DisCoCLIP reimplementation); **ours** = TTN image tower + grammar text tower;
**CLIP-text** = TTN image tower + frozen CLIP text tower.

### The eval pass — do this first, it is the paper's evidence base (no training)

**X1. Image ablation on every checkpoint in the table: real / shuffled / all-zero
images, plus mean pairwise image-embedding cosine.**

This single pass produces **both** things the discussion needs:

1. **the image-invariance column** — whether each model's score uses the image at
   all; and
2. **the blind text-only floor**, because the all-zero arm *is* the text-only
   baseline. No separate blind-baseline run is needed; that collapses two items
   from the earlier list into one.

Why it is first: §4.2's entire reading currently rests on one 2026-06 ARO
checkpoint (0.7168 / 0.7129 / 0.7168, pairwise image cosine 0.9984). It is also
a **risk check with a sharp prediction** — the model that clears SugarCREPE
should be the one that loses accuracy when the image is destroyed. If CLIP-text
turns out to be image-invariant on SugarCREPE too, then no result in the table
is about vision and §6 has to be rewritten. Better to know before writing than
after review.

*Prerequisite:* `image_ablation.py` cannot currently load these checkpoints —
`load_model()` rebuilds `EinsumModel` with no symbols/sizes, and there is no
`text_backbone=clip` path. Rebuild the symbol list via `collect_symbol_sizes`
exactly as `reeval_checkpoint.py` does. Half a day of code, no cluster time.

**X2. Cross-benchmark zero-shot transfer, same pass:** score the ARO-trained
checkpoints on SugarCREPE's test set, and the SugarCREPE-trained ones on ARO,
reporting (word, CCG-type) coverage alongside each number via the Winoground
coverage tooling. Eval only. This is the direct test of the shortcut story — an
ARO-trained grammar text tower should transfer poorly to SugarCREPE if what it
learned was caption plausibility — and it is the natural replacement for the
COCO transfer observation that was cut.

### The runs — three, all pointed at the same vulnerability

**X3–X5. SugarCREPE at a lower word-frequency threshold:
`SUGARCREPE_PREP_WORD_FREQ_THRESHOLD=10`, all three models, linear contractions
throughout.**

One threshold, three runs, one extra point on the SugarCREPE column.

*Why these three and not anything else:* the SugarCREPE column is the paper's
main finding and its single weakest point. Threshold 42 cut 15,003 atoms to
3,162 and left **673 / 229 / 209** train/val/test pairs. The grammar text tower
learns one tensor per (word, CCG-type) symbol, so it is by far the arm most
exposed to that filter — which is exactly the arm that collapsed. The first
question any reviewer asks is whether the collapse is the text-only shortcut
being removed (the claim) or 673 training pairs (an artifact). Two points on the
curve answers it; one point cannot.

*Either outcome is publishable:* if the grammar-text models stay near chance with
substantially more data while CLIP-text stays high, the claim is established on
two data points instead of one. If they climb, the finding becomes "the grammar
tower is data-limited, not shortcut-dependent" — still a real result, and far
better found now than asserted and then contradicted.

*Report per point:* threshold, surviving symbol count, text-tower parameter
count, train/val/test pair counts, accuracy.

### Desk work that replaces a run (no compute)

**D1. Footnote the contraction difference instead of rerunning it.** The two
grammar-text SugarCREPE runs used linear contractions while their ARO and SVO
numbers did not. Since non-linear contractions are out of scope for this paper,
the fix is a methods footnote stating which runs used which, not a rerun. Said
plainly in one sentence it is a disclosure; left unsaid and noticed, it is a
hole. (This is why the earlier draft's top-priority rerun is gone.)

**D2. Budget-consistency fix on the ARO column** (§4.1 item 2) — pick the matched
10-epoch numbers, appendix the full-budget ones.

**D3. Parameter and symbol counts for every row**, including "zero pretrained
vision parameters" for the two TTN-image models. This is where our model looks
best and it costs nothing to add.

**D4. One machine-checked results file** keyed by job id, so the paper's table
and the repo cannot drift.

### Dropped, with the reason

| candidate | why not |
|---|---|
| Non-linear contraction rerun | Out of scope for this paper. Handled by D1's footnote. |
| **Fixed local feature map** (`USE_B1_FEATURE_MAP`, currently off and set by no submit script) | The strongest known lever on the image tower, and I ranked it first before the budget was clear — but a *positive* result forces six retrains to keep the table consistent, and a negative one answers a question the paper does not ask. Wrong experiment for a four-run budget. Flag it in the limitations section as the obvious next step, and note that every TTN tower in the table runs without it. |
| `cp_rank` sweep | Same problem: improves a cell, invalidates the column. |
| Word-order hard negatives for SVO-Swap | Would change the SVO row. SVO-Swap being the one losing cell is fine to report as-is. |
| Overlapping patches | Only reaches the relational cells, and only after a VLM retrain to matter. |
| ~~MNIST~~ | **Reinstated 2026-10-05 — MNIST is required for any image paper.** Cutting it was my recommendation, not a decision taken; three arms are now running (TTN at the paper's config, plain TTN, frozen CLIP + linear probe) and the vision section reports them against the frozen-CLIP tower. See `docs/logs/acl_results_log.md`. |
| Classical synthetic shapes | Still out: the shapes numbers on record are quantum-track, and CLEVR attributes already covers attribute binding. Revisit only if §4 needs a fourth rung. |
| COCO | Unverifiable and out of scope (D4 in the original plan). |

### In one line

**Fix `image_ablation.py`, run one eval pass over the existing checkpoints
(X1+X2), launch three SugarCREPE runs at threshold 10, do the four desk items,
and start writing.** Everything else on the earlier list either changes a number
the table depends on or answers a question this paper is not asking.

---

## 10. Experiment table and cluster parallelism

**Short answer: no, not all in parallel.** There are two independent chains, each
two deep — a code fix gating an eval fan-out, and a dataset build gating three
training runs. Nothing crosses between the chains, so both start at once, and at
peak you have up to twelve jobs running simultaneously.

| # | experiment | kind | resource | depends on | can run in parallel with |
|---|---|---|---|---|---|
| **1** | Fix `image_ablation.py` loader (rebuild symbol list via `collect_symbol_sizes`; add `text_backbone=clip` path) | code, local | none | — | everything |
| **2** | Fix dataset prefix/suffix mismatch (see ⚠ below) | code, local | none | — | everything |
| **3** | SugarCREPE threshold-10 dataset build (`SUGARCREPE_PREP_WORD_FREQ_THRESHOLD=10`) | prep | 1 CPU job, `tmem=16G`, `h_rt=6:0:0` | 2 | 1, 4, 5 |
| **4** | (word, CCG-type) coverage: SugarCREPE vocabulary vs the ARO-trained symbol inventory | analysis | local or 1 small CPU job | — | all |
| **5** | Image ablation — real / shuffled / all-zero + pairwise image cosine, **one job per checkpoint** (3 models × ARO, SVO, SugarCREPE ≈ 9 jobs) | eval | 9 jobs, GPU optional, short | 1 | all; the 9 are mutually independent |
| **6** | Cross-benchmark transfer: ARO-trained → SugarCREPE test, SugarCREPE-trained → ARO test | eval | ~6 short jobs | 1, (4 to interpret) | all |
| **7** | SugarCREPE threshold-10 training — frozen-CLIP-image + grammar-text | train | GPU, `tmem=32G`, `h_rt=48:0:0` | 3 | 8, 9, and all of 5/6 |
| **8** | SugarCREPE threshold-10 training — TTN-image + grammar-text (ours) | train | same | 3 | 7, 9, 5, 6 |
| **9** | SugarCREPE threshold-10 training — TTN-image + CLIP-text | train | same | 3 | 7, 8, 5, 6 |

### The dependency shape

```
2 ──► 3 (prep) ──┬──► 7  (train, GPU)
                 ├──► 8  (train, GPU)
                 └──► 9  (train, GPU)

1 ──► 5 (9 eval jobs, independent of each other)
   └─► 6 (6 eval jobs)        4 ──► (interprets 6)
```

Launch 7/8/9 with `qsub -hold_jid <prep job id>` rather than waiting on the prep
job by hand. 5 and 6 need no hold once the loader fix is in.

### ⚠ Blocker on items 7–9 — the two scripts disagree on the filename

`create_train_dataset.py` writes `{PREFIX}_{split}.parquet` (prefix **before** the
split name, via `SUGARCREPE_PREP_OUTPUT_PREFIX`), while `run.py` reads
`sugarcrepe_full_{split}{suffix}.parquet` (suffix **after** it, via
`SC_ML_DATASET_SUFFIX`). So `SUGARCREPE_PREP_OUTPUT_PREFIX=sugarcrepe_full_thresh10`
produces `sugarcrepe_full_thresh10_train.parquet`, and no value of
`SC_ML_DATASET_SUFFIX` will make the trainer look for that. Add a suffix env to
the creator (or rename after the build). That is item 2, and it must land before
item 3 runs.

**Do not run item 3 with the default prefix.** It would overwrite the existing
threshold-42 parquets that produced the numbers currently in the table — the same
failure mode that already destroyed the reproducibility of SVO's
`_thresh150_lemmafix` base split when `svo_prepare_datasets` was re-run in place.
Write to a new name, keep both.

### Cluster notes that bear on running these together

- **`tmem` is per slot on this cluster.** A job with no `-pe smp` gets one slot's
  worth; the existing scripts are already set up correctly, so just don't add
  slots without scaling `tmem`.
- **Only one CCG-compiling job at a time.** All such jobs share the bobcat
  diskcache, and concurrent jobs on different nodes corrupt the SQLite file over
  NFS. Item 3 is the only one here that touches it, so one threshold is safe —
  this is the reason not to launch several thresholds at once.
- **polars needs AVX; node `arbuckle` lacks it** and dies with SIGILL. The prep
  job (item 3) is the polars-heavy one. The env fix is `polars[rtcompat]`.
- **GPU queue depth is the only real contention.** Items 7–9 ask for a GPU each,
  but these are tiny runs (673 training pairs at threshold 42; more at 10), and
  the earlier threshold-42 versions of these same three runs completed inside the
  48-hour limit with early stopping around epoch 88. The eval jobs in 5 and 6 are
  short and can be CPU-only if the GPU queue is busy.
- **Distinct run names** (`RUN_NAME=...`) per job, so the three training runs and
  the nine ablation jobs don't collide in the output directory.

### Suggested launch order

1. Items 1, 2 and 4 are desk work — do them first, same day (1 and 2 are small,
   4 is an analysis script).
2. `qsub` item 3; immediately `qsub -hold_jid` items 7, 8, 9.
3. `qsub` items 5 and 6 as soon as the loader fix is in — they do not wait for
   the prep job at all.
4. Start writing §3 and §5 of the paper while all of it runs.
