# COLING 2027 short paper (4 pages) — plan and decisions

**Working title:** *Structure-Informed Vision–Language Models with Tensor Networks*

**Status:** plan agreed 2026-10-07. Supersedes `docs/plans/acl_paper_plan.md` (5-page ACL
framing); the experiments and their provenance remain in `docs/logs/acl_results_log.md`.

**Format:** short paper, 4 pages main body. After the conclusion, a mandatory
Limitations section (and optional Ethics), not counted. References and appendix
unlimited. ARR template.

---

## 1. Framing

Advocate **structure-informed VLMs** and argue tensor networks are the right tool.
DisCoCLIP puts structure on the text side only (CCG-guided contraction) and uses a
frozen CLIP image tower. We put structure on **both** sides: a grammar tower and a
spatial-quadtree TTN image tower, trained from scratch, **zero pretrained
parameters**.

Claim, as the data supports it: **competitive with DisCoCLIP, ahead on ARO, with no
pretrained vision component.** Not "beats DisCoCLIP everywhere": on SVO we are 1.0
point below the frozen-CLIP-image model on the same split (0.9171 vs 0.9274).

Image-only angle: **parameter efficiency** of the TTN tower.

---

## 2. Decisions made

### Scope: what the paper never mentions
- Quantum anything.
- COCO.
- Non-linear contractions (all reported runs are linear).
- That we reproduce / train our own DisCoCLIP. **No row is ever labelled "DisCoCLIP
  (our training)"**; rows are named by their towers ("frozen CLIP image + grammar
  text"). DisCoCLIP appears only as a cited published row.
- `classical_bare`. There is one classical TTN. (`classical_bare` only exists as a
  control for a quantum counterpart.) In the thesis binding table use the
  `classical_full` arm.
- Synthetic shapes (cut).
- MDEs and error bars: **reported nowhere**, for consistency (the VLM runs are
  single-run). Point estimates only. Consequence: claim ordering only where the gap
  is visibly large; do not call small gaps wins or losses.
- No experiment codenames (M1/M2/M3) in any text.

### Content decisions
- **Keep CIFAR-10**, one sentence: the fixed local feature map is what makes the TTN
  trainable (0.5168 with it, 0.1574 without). State that it does not reach CNN level
  on photos (CNN 0.7842, ResNet-18 0.7569, same budget).
- **Vision probes differ from the VLM tower, and that is fine.** The CLEVR probes use
  the small (551-parameter) TTN; the VLM tower is 7.1M parameters with the feature
  map at rank 128. State what is expanded in the VLM and justify it: the VLM images
  are larger (64×64 vs 16×16 crops). MNIST uses the VLM tower itself.
- **ARO image-blindness goes in the Discussion**, together with the finding that a
  trained image tower still helps ARO through training (a blank image scores the same
  at test time; a frozen random tower scores lower). A collapsed image tower does not
  mean the tower is useless: it shapes what the text side learns.
- **SVO number: 0.9171 (full test set, 1,833 rows), not 0.9316.** 0.9316 is 477/512,
  a 512-row sample from the ablation script. It is not a post-fix number; there was
  no leak fix.
- **SugarCREPE** is not in the main results. One sentence in Limitations (both
  grammar-text models are at chance; the one model above chance has a collapsed
  image tower). Do not extend the "collapsed tower still helps training" argument to
  it.
- **Binding probe numbers come from the thesis** (no results file for the classical
  arms exists in the repo).

### SVO leakage (must be disclosed)
- Our row-split overlaps train/test far more than DisCoCLIP's released split:
  image overlap 85.9% vs 39.6%, pair overlap 85.4% vs 39.4%
  (`docs/plans/paper_experiments_plan.md`, "What the difference actually is").
- Comparisons between our models are fair (same split). **Our SVO numbers are not
  comparable to the published 0.8355**; do not present that gap as an improvement.
  The published SVO figure goes in a table row with a footnote about the split.
- An overlap-matched split was built and undershoots (frozen CLIP image + grammar
  text drops 0.9274 → 0.7710), so there is no clean matched alternative.
- ARO's test set is fixed, so the published ARO numbers (0.7001 / 0.5581) are a fair
  second reference.

---

## 3. Outline and page budget (4 pages)

| § | content | pages |
|---|---|---|
| 1 Introduction | Why structure; DisCoCLIP structures text only; we structure both; 3 contributions | 0.5 |
| 2 Related work | DisCoCat / DisCoCLIP; tensor-network image models (Stoudenmire & Schwab, Huggins et al., deep TTNs); compositionality benchmarks and their shortcuts | 0.3 |
| 3 Model | Grammar text tower; quadtree TTN image tower, fixed local feature map; contrastive objective; parameter counts. **Figure 1** | 0.7 |
| 4 Vision | MNIST; CLEVR perception, relation, binding; CIFAR sentence; what the VLM expands. **Table 1** | 0.8 |
| 5 Vision–language | Setup (ARO, SVO, SVO leakage sentence); main results. **Table 2** | 0.8 |
| 6 Discussion | ARO image-blind; tower helps training; SVO is the grounded benchmark. **Table 3** | 0.6 |
| 7 Conclusion | | 0.1 |
| Limitations (uncounted) | see §6 | — |

### Figure 1
Two contraction trees side by side (CCG parse for the text, spatial quadtree for the
image) joined at the contrastive head. Does not exist; needs drawing.

### Table 1 — vision probes (no error bars)
Sources for the rows below; **attributes and relations from the 10-seed JSONs, binding
from the thesis, MNIST from the log** (one source per column group):

| group | TTN | MLP, parameter-matched | MLP, larger | floor |
|---|---|---|---|---|
| CLEVR attributes (16×16): colour / shape / material / size | 76.6 / 46.3 / 61.2 / 97.7 (551 params) | 26.2 / 36.9 / 53.5 / 84.8 | 90.4 / 64.5 / 81.8 / 99.1 (1186 params) | 15.2 / 35.4 / 50.2 / 50.6 |
| CLEVR relation (4-way) | 51.3 | 41.6 | 65.4 | 26.6 |
| Binding probe (32×32 composites) | 93.2 (942 params); shuffled 49.3 | 94.6 (683 params); shuffled 49.3 | 96.0 (1397 params); shuffled 50.2 | 51.2 |
| MNIST | 98.88 (7.11M params) | — | frozen CLIP + linear probe 89.01 (5,130 trainable) | 10 |

Honest reading to write: the TTN is parameter-efficient on **attributes** (large lead
over the matched MLP) but loses to the larger MLP everywhere. On **binding** the
matched 683-parameter MLP is slightly ahead, so binding supports "the TTN binds
(patch-shuffled control collapses to chance)", not efficiency. MNIST is not
parameter-matched (say so; the comparison is against the frozen-CLIP setup the
baseline uses).

### Table 2 — vision–language, full-test, linear, no error bars
Columns: ARO attribution, ARO relation, SVO overall, trainable params, pretrained
params. Rows named by tower.

| row | ARO attr | ARO rel | SVO overall |
|---|---|---|---|
| DisCoCLIP (published; SVO footnote on split) | 0.7001 | 0.5581 | 0.8355 |
| frozen CLIP image + grammar text | 0.7341 | 0.5997 | 0.9274 |
| **TTN image + grammar text (ours)** | **0.7763** | **0.6041** | 0.9171 |
| TTN image + frozen CLIP text | 0.4676 | 0.4781 | 0.6394 |
| frozen CLIP image + frozen CLIP text (heads only) | 0.7943 | 0.6022 | 0.9367 |

SVO breakdown (obj / subj / verb / SVO-Swap), if space: CLIP+grammar
0.9871 / 0.9554 / 0.8852 / 0.9524; ours 0.9678 / 0.9343 / 0.8842 / 0.8889;
TTN+CLIP-text 0.7189 / 0.5962 / 0.6196 / 0.4127; CLIP+CLIP 0.9549 / 0.9249 / 0.9330 /
not recorded; published 0.8779 / 0.8074 / 0.8242 / 0.9368.
Trainable parameters (ARO): grammar tower 15.93M, TTN tower 7.10M, frozen towers 0.
(SVO grammar tower is 3.11M over 260 symbols.)

### Table 3 — grounding evidence (Discussion)
ARO: real vs blank-image score (CLIP+grammar 0.7031 / 0.7051; ours 0.6895 / 0.6875;
TTN+CLIP-text 0.5020 / 0.4844) and image-embedding cosine (0.649 / 0.987 / 0.992).
Frozen random TTN tower on ARO: 0.6539 / 0.6958 / 0.6030 vs trained 0.6986 / 0.7763 /
0.6041. SVO: caption-swap drops to chance (ours 0.9316 → 0.4668; CLIP+grammar
0.9297 → 0.4453) with image cosine 0.0135 (ours) vs 0.7295 (frozen CLIP).
**These ablation figures are 512-row samples**; see open items.

---

## 4. Discussion points (§6)
1. ARO is passable without an image: all models score the same with a blank image,
   and a frozen random image tower nearly reproduces the published numbers. ARO
   cannot compare image towers.
2. The trained tower still matters through training: trained vs frozen-random tower
   is worth +4.5 overall / +8.1 attribution; the relation subset is unaffected
   (0.6041 vs 0.6030). A collapsed embedding at test time does not make the tower
   useless.
3. SVO-Probes is the benchmark whose decision needs the image, and there the
   from-scratch tower matches frozen CLIP while keeping image embeddings far better
   separated.
4. Parameter story: the fully tensorial model has no pretrained parameters.

## 5. Introduction claims to avoid
- "Better than DisCoCLIP" without qualification.
- Any SVO gain over the published figure.
- Any ARO gain attributed to the vision tower.
- Efficiency claims from binding or MNIST.

## 6. Limitations section (content)
- SVO split overlap (85.9% / 85.4%) vs the reference's (39.6% / 39.4%); SVO numbers
  not comparable to the published figure.
- ARO does not test grounding (cross-reference the Discussion).
- SugarCREPE: both grammar-text models at chance; not reported as a column.
- Vision probes use a smaller tower than the VLM; MNIST not parameter-matched.
- Scale: ≤ 37k training pairs; grammar tower has one tensor per symbol (sparse,
  memorises when data is small). Out of scope: CLIP-scale comparison.
- No error bars; single-run VLM results.

---

## 7. Open items before writing the tables
1. **SVO sampling.** The ablation numbers (Table 3, SVO rows) are 512-row samples
   while Table 2 is full-test. Re-run the ablation on all 1,833 rows (cheap) or
   label them as sampled. The results log contradicts itself on this (lines 566 vs
   690).
2. **Overlap discrepancy.** The ACL log quotes 51.6% test-image overlap on the
   reference's CSVs; the plan's table says 39.6%. Find the denominators before
   quoting either.
3. **Binding numbers**: thesis only. Confirm they were run with the
   `classical_full` tower and the patch-shuffled control as written.
4. **Matched MLP parameter count** for the CLEVR attributes/relations rows is
   recorded as "—" in the JSON; retrieve it for Table 1.
5. **CLIP image + CLIP text**: SVO-Swap not recorded; and it has a trained
   alignment head, unlike the other rows. Footnote it.
6. Parameter and symbol counts for every Table 2 row.
7. Single results file (CSV/JSON keyed by job id) so every table cell is traceable.
8. Figure 1.
9. Related-work citations: `stoudenmire2016`, `huggins2019tn`, `ttn_images` are in
   `paper/thesis/references.bib` and not yet cited anywhere in the paper.
10. Port to the ARR/COLING template.
