# Blind external review of `paper/next/` (2026-12-27)

A fresh reviewer saw only the paper text (no code, docs or experiments) and recommended **borderline-to-reject**
(soundness 2/5, excitement 3/5). Below: the five gaps as a paper-only reader would state them, the author's response,
and what the repo records show. Written so it can be shared with the supervisor.
Nothing here has been applied to the paper. Paper edits happen only when the author says "write it".

## 1. The ARO headline is not shown to be a fair comparison (high)
**Criticism.** The abstract's main claim is "outperforms DisCoCLIP on ARO by 7.6 (attribute) and 4.6 (relation)". The paper
does not say where the DisCoCLIP numbers come from or how settings were chosen for either model on ARO; the Appendix says only
that SVO settings were selected on validation accuracy. The ARO triplet weight is 40,000 and is unexplained. No variance or
significance is reported; the 4.6-point relation gap is small. Two Discussion comparisons use a zero-shot CLIP, not one trained
on ARO ("16.6 and 8.9 points over a full CLIP model"; "the text tower contributes more than the image tower").
**To resolve.** State the baseline's source; describe how both arms were tuned; add a trained CLIP⊗CLIP baseline or say why not;
qualify wording on small gaps.

**Author's response.** Both models were tuned by a sweep, as in the original DisCoCLIP work, and the best result for each is compared.
Settings may differ per benchmark, as they did for DisCoCLIP (confirmed 2026-12-27: per-benchmark variation is legitimate; it is not a
fairness problem).
**Records.**
- DisCoCLIP row = their published figure (ARO 70.01 / 55.81, SVO 83.55). Our own training of their pipeline scored lower
  (ARO 62.35 / 53.23, SVO 80.53), so the published number is the harder one. Own-reproduction rows are not published.
- SVO sweep selected on validation is recorded (`docs/RESULTS.md` 1b, 1g). **No ARO sweep is recorded** in the docs I searched.
  The Appendix needs one line on how ARO settings were chosen; the author must confirm it.
- DisCoCLIP's repo (`~/Desktop/Dev/discoclip/configs`): `aro_default.yaml` and `aro_grid_search.yaml` set `hard_neg_loss_weight: 0`;
  `experiments/aro_baseline.yaml` sets 1.0. Which config produced their published 70.01 is not known. Not a fairness issue given the above.
- No fine-tuned CLIP⊗CLIP baseline on ARO exists.

## 2. The SVO explanation is not tested (high)
**Criticism.** The paper explains the SVO shortfall by the small training set (5,286 pairs vs about 37,000 for ARO). The benchmarks
also differ in task, captions, negative type and tuned settings, and no experiment varies training-set size on one benchmark.
Supporting evidence does not establish it: near-orthogonal image embeddings (cosine 0.034) show spread, not usefulness; λ=0 being
optimal says the extra loss did not help, not that the tower learned the images; "the only other candidate is the failure of
alignment" is an elimination over the authors' own list and omits e.g. a weak natural-image encoder (Limitations: 51.7% on
CIFAR-10). Abstract/intro say "we attribute"; Conclusion says "This is because".
**To resolve.** Present as a hypothesis; make wording consistent; state which components were validated and on what; drop
"the only other candidate"; or add a data-scaling result.

**Author's response.** Valid in form, but tested by elimination: each component was validated separately and performs well given
enough data (text tower on ARO; image tower on MNIST and CLEVR). The author also believed naive-split SVO runs with very high scores
support the hypothesis, and that "same parameters" runs show worse performance on SVO.
**Records.**
- ARO is image-blind (blank image 68.60 -> 68.62), so ARO does not validate the image side or alignment.
- Same recipe on both benchmarks (legacy-faithful config): ARO 68.79 (job 7428516); SVO near chance (~0.53 best over 15 early runs;
  ARO-warm-started job 7429309: 0.5096). Early SVO runs predate later fixes (checkpoint collisions, wrong-script jobs): do not quote.
  This does not isolate data size because ARO does not use the image.
- Naive-split SVO (91.71) is **leakage**: 83.9% test-image overlap vs 51.6% on DisCoCLIP's split; same hyperparameters on their split
  give 72.71. Training volume nearly equal (5,495 vs 5,286). Withdrawn; not support for the hypothesis (`docs/RESULTS.md` section 6).
- Data scale within SVO is flat: 5,286 -> 14,612 rows gave 71.7-75.2 (section 1d). Rows came from the same image pool.
- Natural-image evidence: CIFAR-10 51.7% vs small CNN 78.4% and ResNet-18 75.7% (matched budget, `acl_results_log.md`; setups differ).
- Twelve other changes gave about 1 point or nothing (section 1g).
- Not found: any run varying data size alone (e.g. ARO subsampled to ~5,286 rows).
- Headline caution (author decided to keep): the 74.30 SVO headline (job 7501001, 4x repeated sampling, seed 42) did not replicate:
  that config's 3-seed mean is 73.49 +/- 1.22 (plain config 73.94 +/- 0.23); section 1i.
**Proposed fix.** Call the data-size account a hypothesis ("consistent with", not "because"); say which components were validated
and on what; drop "the only other candidate". Author's call whether to keep the stronger wording.

## 3. The image-only results are narrower than they are presented (medium)
**Criticism.** Abstract/intro say the tower outperforms frozen CLIP on colour, size and relation. Size is 97.8 vs 97.7; colour is a
2.7-point gap. The CLEVR test set is small (512 images), images are 16x16 crops upsampled to 224x224 for CLIP, and CLIP stays at
50-54% on relation at every resolution, which suggests the probe or task limits it. CLIP at 89.0% on MNIST is below commonly
reported linear probes. The comparison is an end-to-end tower with a few thousand parameters vs a frozen 87M encoder with a linear
head. CLIP's binding result is missing from the table; no from-scratch conventional baseline is included.
**To resolve.** State the probe protocol; soften size/colour claims; add a CLIP binding row; add a from-scratch baseline at matched
size or explain why not.

**Author's response.** None recorded yet (the author asked about the noise floor; see below).
**Records.**
- Noise floor (5 seeds per arm, `mde_unpaired` from `phase15_common.py`, TTN bond 8 / CP rank 8 vs frozen CLIP, 16x16):

  | head | TTN | CLIP | diff | min. detectable | verdict |
  |---|---|---|---|---|---|
  | colour | 92.20 +/- 5.08 | 89.55 +/- 1.45 | +2.65 | 6.07 | **unresolved** |
  | shape | 48.59 +/- 8.85 | 77.03 +/- 1.49 | -28.44 | 11.15 | CLIP better |
  | material | 63.73 +/- 12.93 | 85.55 +/- 1.20 | -21.83 | 16.12 | CLIP better |
  | size | 97.83 +/- 0.77 | 97.73 +/- 0.55 | +0.09 | 1.00 | **unresolved** |
  | relation | 63.61 +/- 2.01 | 53.46 +/- 1.89 | +10.15 | 2.85 | TTN better |

  Only relation is supported. Proposed wording (no seeds in the paper): abstract/intro "outperforms frozen CLIP features on the
  relation task of CLEVR, and matches it on colour and size"; image-only section "matches CLIP on colour and size, trails it on
  shape and material, and on relations reaches 63.6%, ten points above frozen CLIP".
- The MNIST 89.0% is our own measurement under the same 64x64 linear-probe pipeline, not a published figure. No stronger CLIP
  probe exists in the repo.
- From-scratch baselines exist only in older image-only logs (`acl_results_log.md`, 16x16 CLEVR crops, 10 seeds): an MLP reference with
  1,186 params scored colour 90.4, shape 64.5, material 81.8, size 99.1, relation 65.4 +/- 14.7, i.e. ties the TTN on relation within noise
  and beats it on shape/material. **Comparability to the paper's protocol is unverified** (epochs, test size; log calls it a "task-difficulty
  ceiling", not a parameter-matched baseline). Check before sharing: it could undercut the "tree captures relational structure" claim.

## 4. The method is under-specified and the configurations are mixed (medium)
**Criticism.** The text tower is described only as following DisCoCLIP (word representation, initialisation, unseen words,
sentence-to-shared-space map are unstated). The image-tower section describes a learned embedding with tanh, but the
vision-language model uses a fixed feature map, a gated positional embedding and a final linear map; the positional embedding is
never defined. MNIST, CLEVR and VL runs use different tower sizes under one name, and Limitations introduces CIFAR-10 results found
nowhere else. No ablation supports the added components in the VL setting. "Exact mathematical interpretability" (intro) is not
demonstrated. No availability statement.
**To resolve.** One specification table for all configurations; define the added components with ablations; parameter counts; availability statement.

**Author's response.** Recorded; the author will ask the supervisor for input on the appendix table and the 4-page budget.
**Records.** Image-model parameter counts (built locally with the paper's settings; ARO/SVO tower = **7,103,126**):
- Leaf feature projection 6,208; positional embedding 16,385 (256x64 + gate); layer 0: 64 nodes x 6x128x64 = 3,145,728 + 64 gains = 3,145,792;
  layer 1: 16 nodes x 6x128x128 + 16 = 1,572,880; layer 2: 4 nodes x 6x128x256 + residual 256->512 (131,072) + 4 = 917,508;
  layer 3: 1 node x 6x128x512 + residual 512->1024 (524,288) + 1 = 917,505; final LayerNorm 2,048; head 1024->512 524,800.
- Per node cost = R(4d + d') with d' = 2d, i.e. 6Rd. Tree layers are 92% (layer 0 alone 44%); head 7%.
- Other counts: plain tower (CP rank 32) 2.67M (SugarCREPE, 10-epoch ARO appendix runs); MNIST paper tower 7,108,256 (with 10-way head),
  plain about 2.68M; CLEVR paper tower 1,247 (attributes) / 1,148 (relation); CLIP ViT-B/32 image tower 87M frozen (full CLIP 151M).
  CIFAR-10 rank-32 count not recorded (roughly 1.5M by inference from the "6x fewer than 9.18M" note). Text towers: ARO 15.93M, SVO **1.66M** (the paper's run, 167 symbols; the earlier 3.11M / 260 symbols was the withdrawn split),
  SugarCREPE 20.20M.
- The CLIP text tower in the mirror row (TTN image + CLIP text) is **frozen** (`clip_text_model.py`, `requires_grad_(False)`). The paper
  never says so. No smaller CLIP text or image model and no trainable transformer tower were ever run in the VL setting. Only frozen
  `openai/clip-vit-base-patch32` was used; `model_name` is a parameter but no other checkpoint appears in any log.

## 5. The framing is broader than the evidence (medium)
**Criticism.** The intro names SugarCrepe and Winoground and the paper reports neither. "Fully compositional" is tested on two
benchmarks plus one binding probe. ARO can be partly solved from text alone and no text-only or blank-image control is reported. The
CLIP-geometry comparison (0.0654 vs 0.0050) has no matched control on the authors' own model. The Conclusion's quantum paragraph is
speculative. COCO training reaching chance sits uneasily with "towards a fully tensorial VLM".
**To resolve.** Report or drop unreported benchmarks; add text-only and blank-image control; qualify "fully compositional"; state scope.

**Author's response.** Set aside for now.
**Records (for later).** Blank image on ARO 68.60 -> 68.62 and frozen-random tower 69.58 / 60.30 vs trained 77.63 / 60.41 exist but are not in the paper.

## Open checks and decisions (not done)
1. Add one clause to the paper that the CLIP text tower in the mirror row is frozen (answers parts of gaps 1 and 5).
2. Apply the CLEVR wording change (relation only; colour and size "matches"); abstract, intro, image-only section.
3. Check the older CLEVR MLP baseline's protocol against the paper's before sharing.
4. **Check the ARO 10-epoch appendix table (`acl_results_log.md`, non-linear, AlignmentHead):** there TTN image + CLIP text scored attribute 77.78
   vs 74.20 for the grammar text, the reverse of the paper's "text tower matters more". Not the paper's column, but shows the gap depends on configuration.
5. Add an appendix line on how ARO settings were selected (author must confirm), and a parameter-breakdown line for the image tower.
6. Make "attribute/relation" wording on the SVO explanation consistent (We attribute vs This is because), per decision in point 2.
7. Image-tower unmatched-tower control (trainable transformer text tower from scratch) does not exist; new code needed if wanted.
8. ARR resubmission status and ACL logistics still open (see `docs/NEXT_STEPS.md`).
