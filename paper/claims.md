# Claims ledger

One row per number or claim in `next/`. Source of truth for the numbers is `docs/RESULTS.md`; this file
maps each paper cell to its job id and file. **Status** is `ok`, `decision` (user must choose), or `unverified`.
Audit date 2026-12-23. Problems are explained in `docs/PAPER_STATE.md` §3.

## Provenance of the mirror row and basis mismatches (2026-12-23)

The paper reports no seeds. The table cells come from different runs; kept as is on purpose.
- Ours ARO 77.63 / 60.41: Step 1, job 7447354, seed 42. Mirror ARO 46.55 / 47.89: Wave B mean (seed count unclear). A same-pipeline mirror run exists (Step 1, job 7447090: 46.76 / 47.81).
- Ours SVO 74.30: job 7501001, `_neg3` repeated sampling, triplet 0, seed 42. Mirror SVO 56.31: Wave B on plain 5,286 rows, jobs 7500276/81/86 (two of three seeds). Candidate 57.65 (3 seeds) not adopted: no job-level record, same experiment.
- Job logs could not be re-read: SSH to `knuckles` gave a changed-host-key warning (not bypassed).

## Vision–language (`tables/vl.tex`, `tables/svo_subsets.tex`)

| cell | value in draft | source | status |
|---|---|---|---|
| TTN⊗DisCoCat ARO attr / rel | 77.63 / 60.41 | single seed 42; mean of seeds 43 and 44 74.75 / 60.00 (RESULTS.md says 3-seed; run log lists 43, 44); same-seed rerun job 7500274: 76.70 / 57.89 | decision |
| TTN⊗DisCoCat SVO overall / swap | 74.30 / 85.26 | job 7501001, seed 42, does not replicate (3-seed config mean 73.49 / 81.40). Plain config 3-seed: 73.94±0.23 / 80.35±4.97; seed 43 job 7500282: 74.19 / 84.21 | decision |
| TTN⊗DisCoCat SVO subj / verb / obj | 72.16 / 72.68 / 78.82 | job 7501001 | decision (follows row above) |
| TTN⊗CLIP ARO attr / rel | 46.55 / 47.89 | `docs/RESULTS.md` §1 | ok |
| TTN⊗CLIP SVO overall | 56.31 | stale: final 3-seed 57.65±2.40, swap 45.96±10.11 (`docs/RESULTS.md` §1e) | stale |
| DisCoCLIP Compact ARO / SVO / swap | 70.01 / 55.81 / 83.55 / 93.68 | published (DisCoCLIP paper) | ok |
| DisCoCLIP SVO subsets | 80.74 / 82.42 / 87.79 | published | ok |
| CLIP, OpenCLIP rows | 61.00 / 51.53 / 82.36; 59.13 / 50.71 / 85.71 | copied from DisCoCLIP paper, not in repo | unverified |

## Small transformer controls (added 2026-12-28; fully transformer row in `tables/vl.tex` and +5.8 / +3.7 in `intro.tex` since 2026-12-30)

| cell | value | source | status |
|---|---|---|---|
| TTN⊗small text: ARO attr / rel, SVO, swap | 72.80 / 58.90, 73.27, 71.58 | `docs/RESULTS.md` §7; `runs/logs/small_clip/{aro,svo}_lr0.001.log`, seed 42 | ok; single run, text lr untuned |
| small image⊗grammar: ARO attr / rel, SVO, swap | 79.86 / 59.67, 73.05, 72.63 | `docs/RESULTS.md` §7; `runs/logs/small_clip/{aro,svo}_smallimg_grammar_lr0.001.log`, seed 42 | ok; single run |
| small image⊗small text: ARO attr / rel | 71.83 / 58.90 | `docs/RESULTS.md` §7; `runs/logs/small_clip/aro_smallimg_smalltext_lr0.001.log`, seed 42 | ok; single run |
| small image⊗small text: SVO, swap | 70.62, 65.26 | `docs/RESULTS.md` §7; `runs/logs/small_clip/svo_smallimg_smalltext_lr0.001.log`, seed 42 | ok; single run |

| ARO training epoch, TTN vs image transformer (both with small text transformer) | 37 s vs 96 s | median per-epoch train time from `runs/logs/small_clip/aro_lr0.001.log` and `aro_smallimg_smalltext_lr0.001.log`, M3 Pro | wall-clock from training logs, not a controlled benchmark; TTN needed more epochs (best 85 vs 35) |
| image transformer out of memory at 256 patches, batch 128 | — | `docs/RESULTS.md` §7 | no log kept in `runs/logs/small_clip/` |

| quantum image tree size: 66,146 (8,592 + 1,746 + 55,808), 1,536 qubits; ~100,000 at 10 layers | `appendix.tex` app:quantum, `conclusion.tex` | arithmetic from the stated design (2026-12-30), not an implemented or trained circuit | estimate |
| quantum text circuits 10K–100K; two orders fewer than CLIP | `conclusion.tex`, `appendix.tex` | Limbäck-Stokin et al., DMR 2026, pp. 119, 121 | published |

## Vision (`tables/vision.tex`, `sections/image_tasks.tex`)

| cell | value | source | status |
|---|---|---|---|
| CLEVR TTN vs frozen CLIP, 5 seeds | colour 92.2/89.5, shape 48.6/77.0, material 63.7/85.6, size 97.8/97.7, relation 63.6/53.5 | `qnlp/image_tower/classification/quantum/results/c9_bigger_tree.json`, `c8_clip_probe.json`; `docs/analysis/clevr_clip_vs_tree.md` | ok |
| TTN parameters | 1,247 (attributes), 1,148 (relation) | same | ok |
| Binding probe | 93.2; shuffled 49.3 | thesis (frozen) | source: thesis |
| MNIST TTN / frozen CLIP | 98.9 / 89.0; cosine 0.001 / 0.94 | jobs 7491351–53; `docs/logs/acl_results_log.md` | ok (not parameter-matched) |
| CIFAR-10 | 97.2 MNIST learned embedding, 15.7 CIFAR; 51.7 with fixed map | `docs/logs/ttn_cifar_experiments.md` | ok |

## Discussion

| claim | source | status |
|---|---|---|
| gated GELU +2.5 attr / +0.7 rel; "larger memory footprint" | thesis, "Non-Linear Contractions" (77.65→80.13, 59.78→60.44) | source: thesis (frozen) |
| SVO shortfall is due to the 5,286-row training set (abstract, intro, discussion, conclusion) | contradicted by the data-scale sweep, flat 71.7–75.2 over 5,286→14,612 rows (`docs/RESULTS.md` §1d) | conflict |
| abstract: TTN beats frozen CLIP on CLEVR colour, size, relation | 92.2/89.5, 97.8/97.7 (tie), 63.6/53.5 | ok; size is a 0.1-point tie |
| CLIP embedding moves 0.0654 on object replacement vs 0.0050 on rearrangement (13×) | `qnlp/image_tower/classification/clevr/run_c7_clip_geometry.py`; thesis | sentence fixed by supervisor; number unverified (no results file) |
| ARO image-blind (68.60 → 68.62, cosine 1.0000) | `qnlp/discoviz/diagnostic/image_ablation.py`; `docs/RESULTS.md` §1 | not yet in draft |
| frozen random tower 69.58 / 60.30 vs trained 77.63 / 60.41 | jobs 7491356, 7495277 | not yet in draft |
| SVO grounded: caption swap 72.08 → 51.95, image cosine 0.03 vs 0.73 | `docs/RESULTS.md` §1; ablation is a 512-row sample | not yet in draft |

## Appendix (`tables/hparams.tex`)

| cell | value in draft | correct value | status |
|---|---|---|---|
| SVO image lr / batch | was 1e-3 / 128 | **fixed 2026-12-23** to 3e-4 / 64 (selected config, `docs/RESULTS.md` §1b/§1c). Job 7501001's own log not re-read (cluster key warning). The old values match a sweep arm (lr 1e-3, bs 128) that also scored 74.30 overall but 76.84 swap | fixed, log unconfirmed |
| ARO column | batch 128, image lr 5e-5, triplet 40,000 | matches `aro_contrastive/config.py` defaults; confirm in the run log | unverified |
| Parameter counts (appendix table `tab:params`) | image tower ARO/SVO 7,103,126 (built locally, B1 map, CP rank 128); MNIST 7,108,256; CLEVR 1,247 / 1,148; text tower ARO 15.93M (2,719 symbols), SVO 1.66M (167 symbols, `_e1_refdata`, 1,656,832) | `docs/logs/acl_results_log.md`, `docs/RESULTS.md` section 1i, `phase15`/`c9_bigger_tree.json`; image tower counted by instantiating `TTNImageModel` 2026-12-28 | ok; ARO text count from the rebuilt checkpoint, not re-run |
