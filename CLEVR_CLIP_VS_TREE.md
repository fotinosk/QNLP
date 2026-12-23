# CLEVR: frozen CLIP vs a bigger CP quad-tree (2026-10-08)

Two questions, both run locally, 5 seeds, 30 epochs, identical splits, heads,
optimiser (AdamW, weight_decay 1e-4), summed multi-head cross-entropy and
last-5-epoch scoring (`phase15_common`'s protocol with `test_samples=512`).

1. How does frozen CLIP do on the CLEVR tasks **using the same downsampled
   images the TTN tower sees**? -> `run_c8_clip_probe.py`
2. Does a tree of ~1100 parameters -- above the quantum-matched cap every
   earlier classical arm was held to -- do better? -> `run_c9_bigger_tree.py`

## Results, 16x16 (the TTN's own input resolution)

| task / head | TTN bond2 r16 (1,253p) | TTN bond4 r8 (899p) | TTN bond8 r8 (1,247p) | CLIP frozen (87M) | majority floor |
|---|---|---|---|---|---|
| color | 67.5 +/- 9.3 | 78.5 +/- 16.1 | **92.2 +/- 5.1** | 89.5 +/- 1.5 | 15.2 |
| shape | 40.8 +/- 5.6 | 47.1 +/- 12.9 | 48.6 +/- 8.9 | **77.0 +/- 1.5** | 35.4 |
| material | 50.8 +/- 1.5 | 58.3 +/- 9.2 | 63.7 +/- 12.9 | **85.6 +/- 1.2** | 50.2 |
| size | 96.7 +/- 2.8 | 97.7 +/- 1.3 | 97.8 +/- 0.8 | 97.7 +/- 0.6 | 50.6 |
| **relation** | 56.5 +/- 2.5 | 61.6 +/- 2.5 | **63.6 +/- 2.0** | 53.5 +/- 1.9 | 26.6 |

Relation arms carry slightly fewer parameters (1,220 / 844 / 1,148) because the
task has one head rather than four.

## CLIP across resolutions -- is it resolution-bound or representation-bound?

| head | 16x16 | 32x32 | 64x64 |
|---|---|---|---|
| color | 89.5 +/- 1.5 | 91.5 +/- 0.6 | 90.1 +/- 0.3 |
| shape | 77.0 +/- 1.5 | 92.7 +/- 1.2 | 95.7 +/- 0.5 |
| material | 85.6 +/- 1.2 | 92.9 +/- 0.6 | 95.4 +/- 0.6 |
| size | 97.7 +/- 0.6 | 98.1 +/- 0.5 | 97.8 +/- 0.6 |
| **relation** | 53.5 +/- 1.9 | 52.3 +/- 1.2 | 50.5 +/- 1.4 |

Only `shape` is resolution-bound. **Relations are flat at ~51-54% across an 16x
pixel increase**, against a 26.6% floor -- so CLIP's relational weakness is
representational, not a downsampling artefact.

## Readings

1. **A 1,148-parameter tensor network beats frozen CLIP ViT-B/32 on relations by
   ~10 points** (63.6 vs 53.5) on identical images, and CLIP does not close the
   gap with 16x more pixels.
2. **The quantum-matched parameter cap was the binding constraint on relations.**
   Every classical arm in C1-C6 was rejected above the quantum model's
   few-hundred-parameter count, so the classical tree had never been measured
   where capacity helps. Relations scale monotonically with capacity
   (56.5 -> 61.6 -> 63.6), as does colour (67.5 -> 78.5 -> 92.2).
3. **The win/loss split mirrors the VLM results.** The tree wins on the
   relational task, colour and size; it loses heavily on shape and material --
   the heads that need appearance recognition rather than spatial structure.
   Same asymmetry as ARO-relation winning while SVO loses.

## Caveats that must travel with these numbers

- **Not parameter-matched, and not meant to be.** CLIP contributes ~87M
  pretrained vision parameters distilled from 400M image-text pairs; only its
  readout is trained here. This is "frozen pretrained features vs a
  from-scratch tensor network", never an equal-capacity claim.
- **The TTN's attribute heads are high-variance** (+/- 9-16 on colour, shape,
  material against CLIP's +/- 0.3-1.5). The relation comparison is tight on both
  sides and is the one to lean on; the attribute comparisons are not settled.
- **bond_dim 8 is wider than the quantum tree's faithful bond_dim 2**, so the
  winning arm is classical-only. The quantum-comparable arm (bond 2) reaches
  56.5 on relations -- still above CLIP, but by 3 points, within ~1.3 pooled
  standard deviations.
- Upsampling 16x16 to CLIP's required 224x224 is bicubic and adds no
  information, so CLIP is not handicapped on pixels at the 16x16 row.
- This answers the limitation `run_c7_clip_geometry.py` states about itself: it
  measured embedding geometry and flagged that a probe might still recover
  binding from a low-variance direction. A probe does recover attributes -- and
  still does not recover relations.

Raw: `qnlp/image_tower/classification/quantum/results/c8_clip_probe.json`,
`c9_bigger_tree.json`.
