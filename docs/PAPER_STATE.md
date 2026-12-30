# Paper state

Audit date: 2026-12-23. Compares `paper/submissions/coling2027/acl_latex.tex` (last edited 2026-10-13) against
`docs/RESULTS.md` (source of truth, last updated 2026-10-08) and `docs/plans/coling_short_paper_plan.md`.
Nothing here has been edited in the paper. Every item is a finding for the user to decide on.

## 1. Current state

- **2026-12-28: small transformer controls run locally** (`docs/RESULTS.md` sections 7 and 7b; no learning-rate sweep, author's decision 2026-12-29). This contradicts
  the draft in `paper/next/`: the small model is far above chance; the sizes are matched, not "an order of magnitude" apart;
  a small image transformer with grammar text matches or beats TTN with grammar text on ARO, so the ARO gain over DisCoCLIP
  is not specific to the tree network; against a *trained* small text transformer the grammar tower leads by 4.8 / 1.5, not 31.1 / 12.5.
  On SVO the from-scratch scores are mostly recall of training pairs (39% of test rows repeat a training
  (caption, positive image) pair). No paper edits made.
  **Handoff for the paper changes: `docs/plans/paper_revision_after_controls.md`.**
- **Submission:** COLING 2027 short paper, desk-rejected. **Reason unknown** (not in the repo; ask the user, and ask what the new target venue, page limit and deadline are).
- **Title:** *Structure-Informed Vision-Language: Towards a Fully Tensorial Vision Language Model.* Authors: Kyriakides, Sadrzadeh.
- **Template:** ACL style (`paper/submissions/coling2027/acl.sty`, `[review]` option), 11pt. The last local build `paper/submissions/coling2027/acl_latex.pdf` is 7 pages in total
  (body + Limitations + references + appendix; the split is not recoverable without opening it). Whether the body met the 4-page limit is **unverified**.
  Possible desk-reject causes to check against the desk-reject email: length, format/anonymity, a mandatory section, scope. These are hypotheses, not findings.
- **Sections in the tex:** Intro; Tensors for Text; Tensors for Images; Tensors for Image-Text Alignment; Image-Only Tasks (MNIST, CLEVR, Table 1);
  Vision–Language Tasks (Setup, Results, Tables 2–3); Discussion; Conclusion; Limitations; Appendix (hyperparameters, MNIST, CLEVR, CIFAR).
- **Writing workflow:** Overleaf. Never compile. Draft in chat, write the file only on "write it".
- **Bibliography:** `paper/submissions/coling2027/custom.bib` (32 entries cited in the last build).

## 2. What the paper claims, and the evidence behind each claim

| claim in the paper | evidence | status |
|---|---|---|
| TTN reaches 98.9% on MNIST; frozen CLIP + linear probe 89.0% (cosine 0.001 vs 0.94) | `mnist_probe.py`, jobs 7491351–53, `docs/logs/acl_results_log.md` | solid. Not parameter-matched (7.11M vs 5,130 trainable); the paper does not say so. |
| CLEVR: TTN beats CLIP on colour, size, **relation (+10)**; loses on shape, material | `docs/analysis/clevr_clip_vs_tree.md`, `c8/c9_*.json`, 5 seeds | solid for relation. See §3 item 7 on the abstract's wording. |
| Binding probe 93.2%, 49.3% when patches shuffled | **thesis only**, no results file in the repo | unverifiable from the repo. Confirm it was the `classical_full` tower. |
| ARO attribution +7.6, relation +4.6 over DisCoCLIP | 77.63/60.41 vs published 70.01/55.81 | single seed. See §3 items 1–2. |
| SVO trails DisCoCLIP by 9.3 overall and on every subset | 74.30 vs 83.55 | direction solid; the figure is not. See §3 item 3. |
| CIFAR-10: 97.2% MNIST but 15.7% CIFAR with learned patch embedding; fixed feature map recovers 51.7% | `docs/logs/ttn_cifar_experiments.md` | the 15.7 differs from the log's 0.1574 by rounding; fine. |
| Gated GELU adds +2.5 attr / +0.7 rel | thesis, §"Non-Linear Contractions" (77.65→80.13, 59.78→60.44) | from the thesis, not from a results file. Do not take the number from the 10-epoch jobs 7450001–3. |

## 3. Problems found in the current draft

Ordered by how much they matter.

1. **The SVO headline is a figure measured not to replicate.** Table 2 and Table 3 use 74.30 / 85.26 (job 7501001, seed 42, repeated-sampling config).
   Its 3-seed mean is 73.49±1.22 / 81.40±5.79. The plain config is **73.94±0.23 / 80.35±4.97** (3 seeds). The user chose 74.30 knowingly
   (STATUS §1i). The honest alternatives, all within 1 item on the 95-row swap set: the 3-seed mean, or seed 43 of the plain config
   (job 7500282, 74.19 / 84.21, no dataset caveat). The subset numbers (72.16 / 72.68 / 78.82) come from the same single job.
   The paper does not describe the 4× repeated sampling, and the user's style rule says not to mention it.
   **Decision needed from the user before resubmission**: keep, switch to the 3-seed mean, or switch to seed 43.
2. **The ARO headline is also single-seed.** 77.63 / 60.41 (seed 42). mean of seeds 43 and 44 74.75 / 60.00 (RESULTS.md labels it 3-seed; `docs/logs/coling_run_log.md` "Reporting decision" lists seeds 43, 44 only). A same-seed re-run gave 76.70 / **57.89**,
   which cuts the relation margin over published to +2.1 and makes 60.41 the least supported cell. The claim "ahead of DisCoCLIP" survives every variant.
3. **Mirror row is out of date.** Paper: TTN ⊗ CLIP SVO 56.31 (2 seeds). Final 3-seed: **57.65±2.40 overall, 45.96±10.11 swap** (STATUS §1e).
4. **Appendix hyperparameter table is wrong for SVO.** It lists image lr 1e-3 and batch 128. The selected configuration is **image lr 3e-4, batch 64**
   (`triplet_weight 0`, text lr 1e-3, `cp_rank 128`, B1 map, no head). ARO column (batch 128, image lr 5e-5, triplet 40,000, margin 0.2) matches `aro_contrastive/config.py` defaults; confirm against the run's logged config.
5. **Discussion attributes the ARO gain to the image tower.** "Using the TTN improves results over the CLIP image vectors … adding the TTN improved DisCoCLIP by 7.6%".
   The paper's own evidence says otherwise: a blank image scores the same on ARO (68.60 → 68.62), and ARO cannot compare image towers. The defensible version is the one in
   STATUS §5 / PLAN §4: the grammar tower carries ARO; the trained image tower helps only through training (frozen random tower: 69.58 / 60.30 vs trained 77.63 / 60.41).
   `docs/plans/coling_short_paper_plan.md` §5 lists "any ARO gain attributed to the vision tower" as a claim to avoid.
6. **Planned content is missing from the draft.** The plan has a Discussion on ARO image-blindness, the frozen-random-tower control and SVO grounding
   (caption swap 72.08 → 51.95; image cosine 0.03 vs 0.73), plus a Table 3 of grounding evidence. The tex Table 3 is the SVO subset breakdown instead.
   The Limitations section lacks the **SVO split-overlap disclosure** (51.6% test-image / 39.4% pair overlap on DisCoCLIP's own release), which the plan marks as mandatory,
   and lacks "ARO does not test grounding" and "SugarCREPE at chance".
7. **Abstract overclaims on CLEVR.** "outperforms CLIP on CLEVR": Table 1 shows CLIP ahead on shape (77.0 vs 48.6) and material (85.6 vs 63.7). TTN wins colour, size (tie) and relation.
   Safer: "outperforms frozen CLIP on spatial relations".
8. **Factual slip in the Introduction.** "SVO-Probes dataset newly introduced in [discoclip]". SVO-Probes is Hendricks & Nematzadeh (2021, already cited as `hendricks2021probing`); DisCoCLIP introduced **SVO-Swap** and applied the benchmark.
9. **Garbled sentence in the Discussion.** "CLIP's image embeddings move on average by 0.0654 in cosine when replaced by the TTN tower…". The measurement (`run_c7_clip_geometry.py`) is how far CLIP's embedding moves when objects in a scene are *replaced* vs *rearranged* (0.0654 vs 0.0050, 13×); it does not involve the TTN tower. It also comes from the thesis/quantum track. Fix or cut.
10. **Published rows not traceable in the repo.** CLIP ⊗ CLIP (61.00 / 51.53 / 82.36), OpenCLIP (59.13 / 50.71 / 85.71), BLIP: copied from the DisCoCLIP paper. Recheck against it.
11. **Quantum text in the Conclusion** is allowed by the 2026-10-10 revocation of the no-quantum rule, for COLING. Revisit for a new venue.
12. **Zero-shot vs trained rows.** The table separates them with a subheading; STATUS §2 asks for a rule and a caption sentence. Keep that.
13. **Reproduction rows are not published** (user instruction). The paper therefore compares to *published* DisCoCLIP numbers while our own pipeline reproduction landed 3–4 points below them (80.53 vs 83.55 SVO; 62.35 vs 70.01 ARO attribution under their exact protocol). A reviewer who re-runs their code may not get 70.01 either way; be ready to say how the comparison was built.

## 3b. Supervisor's edits (Overleaf download, 2026-12-23) — now the base of `paper/next/`

Title is now *Structure-Informed Multimodal AI: Towards a Fully Tensorial Vision Language Model*. Text edits only; template, bib and tables are unchanged.

**Resolved by their edits** (items in §3): #7 abstract now says CLIP is beaten on "colour, size and relation" only (size is a 0.1-point tie: 97.8 vs 97.7);
#8 SVO-Probes is no longer "newly introduced" by DisCoCLIP ("using the splits of DisCoCLIP"); #9 the CLIP-geometry sentence is rewritten correctly
(0.0654 vs 0.0050, 13×) but its number still comes from the thesis (`run_c7_clip_geometry.py`), not a results file.
Also: gated GELU is now a Discussion paragraph ("we experimented with…, +2.5 attr / +0.7 rel"); the COCO mention in the Conclusion is replaced by "work in progress"; "%" → "points" throughout; Table 3 (SVO subsets) moved into the Discussion.

**Still open:** #1–#6, #10–#13 unchanged. SVO table still uses the single-seed 74.30 / 85.26, and the hyperparameter table is still wrong for SVO.

**New conflicts with the evidence in `docs/RESULTS.md`:**
1. Abstract, Introduction, Discussion and Conclusion attribute the SVO shortfall to the 5,286-row training set ("settling on a compromise … takes many samples. This is not possible in SVO-Probes").
   The data-scale sweep contradicts this: growing the training set 2.8× (5,286 → 14,612 rows, six thresholds) moved SVO between 71.7 and 75.2, flat (RESULTS §1d, §4b). A reviewer who sees the sweep will not accept "more data would fix it".
   The supported statements are: capacity reduction hurts, capacity via vocabulary does nothing, the image tower is sound in isolation; what binds is a from-scratch tower against a frozen CLIP pretrained on 400M pairs (RESULTS §1g). That is a claim about pretraining, not about the 5,286 rows.
2. "Recall that the model did well in ARO, which had 37,000 samples" uses ARO as evidence of successful alignment. ARO is passable with a blank image (68.60 → 68.62), so it says nothing about image–text alignment.
3. "the only other candidate for its low performance is the failure of text-image alignment" is stated as exhaustive. RESULTS §1g lists the levers that were ruled out; the sentence does not follow from what the paper shows.
4. Discussion: "using the TTN improves the results over the CLIP image vectors when there is enough training data" attributes the ARO gain to the image tower; see #5.

## 4. Numbers that must not appear (withdrawn)

SVO **91.71** (leaky split, 83.9% overlap), **71.23** and **56.64** (checkpoint collision), the SVO-Swap 88.89 from the leaky split,
`alignment head worth +12.7`, the frozen-both-towers results, any SVO number from jobs 7498302–03, 05–07, 13–18, 7499808–13, 7500246–54.
Full list: `docs/RESULTS.md` §3.

## 5. Open questions for the user

1. Why was the paper desk-rejected? What is the new venue, page limit, deadline, anonymity rules?
2. Which SVO and ARO headline do we report: single-seed as chosen, or the 3-seed means? (§3 items 1–2)
3. Does the no-quantum / no-COCO / no-non-linear scope from COLING carry over?
4. Is more compute wanted before resubmitting? Candidates: a full-test-set grounding ablation (current numbers are 512-row samples, see §6 item 1), and more ARO/SVO seeds if the headline stays a mean. Figure 1 (two contraction trees side by side) is not drawn yet.
5. Should the uncommitted work be committed, and on which branch?

## 6. Remaining work from the plan that is still open (`docs/plans/coling_short_paper_plan.md` §7)

1. Ablation numbers are 512-row samples while Table 2 is full-test. Re-run on all rows or label as sampled.
2. Overlap denominators: 51.6% (STATUS) vs 39.6% (plan table). Decide and cite once.
3. Binding numbers: thesis only. Confirm arm and shuffle control.
4. Matched-MLP parameter count for CLEVR is "—" in the JSON.
5. Frozen CLIP image + CLIP text row: SVO-Swap not recorded; it carries an alignment head unlike the other rows (footnote it), and the 2026-10-07 decision excluded it from the paper.
6. Parameter/symbol counts per Table 2 row (ARO: grammar 15.93M, TTN 7.10M; SVO grammar 3.11M over 260 symbols on our build, 1.66M over 167 on DisCoCLIP's data — the paper's SVO run uses the latter).
7. One results file keyed by job id: `qnlp/scripts/collect_results.py` exists (uncommitted); run it over `job_outputs/` and commit its CSV.
8. Figure 1.
9. Related-work citations: the plan listed `stoudenmire2016`, `huggins2019tn`, `ttn_images` as uncited. The draft now cites `stoudenmire2016` and `ttn_images`; `huggins2019tn` (Huggins et al., tensor networks for ML) is in neither the tex nor `custom.bib`.
