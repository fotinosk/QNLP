# Handoff: paper changes after the small-transformer controls (written 2026-12-30)

For an agent discussing edits to `paper/next/` with the author. Follow `CLAUDE.md`: draft in chat, edit paper
files only when the author says "write it", never compile. ARR deadline: 4 January 2027.

**Numbers:** `docs/RESULTS.md` sections 7 (results, parameters, settings) and 7b (audit). Sources: `paper/claims.md`.
All runs are finished; nothing is running. This replaces the "MicroCLIP" placeholder
(`docs/plans/microclip_local_runs.md`, now done): every MicroCLIP reference becomes our own models.

## Results (test accuracy, %)

| image + text | ARO attr | ARO rel | SVO | subj | verb | obj | SVO-Swap |
|---|---|---|---|---|---|---|---|
| TTN + grammar (ours, in draft) | 77.63 | 60.41 | 74.30 | 72.16 | 72.68 | 78.82 | 85.26 |
| small CLIP + grammar | 79.86 | 59.67 | 73.05 | 69.61 | 70.32 | 80.53 | 72.63 |
| TTN + small CLIP | 72.80 | 58.90 | 73.27 | 66.82 | 69.99 | 84.16 | 71.58 |
| small CLIP + small CLIP | 71.83 | 58.90 | 70.62 | 66.59 | 66.52 | 80.92 | 65.26 |
| CLIP + grammar (DisCoCLIP, published) | 70.01 | 55.81 | 83.55 | 80.74 | 82.42 | 87.79 | 93.68 |

"Small CLIP" = a CLIP-architecture transformer, random init, trained from scratch, matched in parameters to the
tower it replaces.

## The narrative the author wants

"A fully tensorial model matches or beats a fully transformer one", at the same size, trained from scratch:
+5.8 ARO attribute, +1.5 ARO relation, +3.7 SVO (+3.3 against the plain TTN + grammar configuration).

## Draft claims that have to change

| where | draft says | problem |
|---|---|---|
| Intro | the small model "struggles to surpass random chance" (with `???` and an undefined `Quclip` cite) | ARO 66.00 overall, SVO 70.62 |
| Results | "significantly outperforms MicroCLIP, which only reaches chance levels ... an order of magnitude fewer parameters" | sizes are matched; not at chance; do not claim significance |
| Setup | MicroCLIP definition: 12 to 2 layers, 8 to 2 heads, 512 to 32, "10K-100K", cites DisCoCLIP | not what was run; see RESULTS section 7 |
| `tables/vl.tex` | MicroCLIP row 50.85 / 51.05 / `???` | another group's numbers; replace with our rows |
| `tables/vl.tex` | TTN + frozen CLIP text, SVO 56.31 | out of date; final figure 57.65 (`paper/claims.md`) |
| Discussion | the tree network "improves the VLM results over the CLIP image vectors" | a small transformer image tower does as well on ARO (79.86 / 59.67); the image is ignored there |
| Discussion | text tower matters most (31.1 and 12.5 point drops) | those are against frozen CLIP text; against a trained text transformer the grammar lead is about 5 attribute, 1 relation |
| Abstract, Conclusion | ARO lead over DisCoCLIP reads as a benefit of tensor networks | every small model, including the pure transformer pair, also beats DisCoCLIP on both ARO subsets |

Still holds: our model's numbers; MNIST and CLEVR (untouched by these runs); the SVO explanation
(from scratch on little data), which is now better supported.

## Caveats to weigh when wording

- **ARO does not use the image.** A blank image changes nothing (checked for the three new ARO models here,
  and earlier for ours, 68.60 vs 68.62). Recommended: say so in one sentence.
- **SVO split:** 728 of 1,848 test rows repeat a training (caption, positive image) pair. The three small models score
  95-100 on those and 55-58 on the rest (chance 50). The split is DisCoCLIP's own. Our TTN + grammar SVO model
  has not been stratified (checkpoints are on the cluster). Recommended: one sentence on the overlap.
- **Single runs.** Do not call small gaps (such as 1.5 on relation) wins.
- **The transformers' learning rate was not tuned** (1e-3 only).
- **74.30 / 85.26** comes from training rows repeated 4x (`n_k3_w0`); the plain configuration is 73.94 / 80.35.
  The new runs use each row once. The author regards the repetition as a design choice and does not want it rerun.
  SVO-Swap is where the choice of reference matters (95 items).
- The new runs were on an Apple M3 Pro; our ARO/SVO numbers in the draft are from the cluster.

## Other strengths discussed (beyond accuracy)

- **Text tower size is set by the vocabulary and grammatical types**, not by a chosen depth or width. One factual
  sentence is safe. Do not claim sample efficiency or "no tuning needed": untested, and the author sees it as a
  separate paper. Counter-points: wire dimension 512 and bond 10 are still choices; unseen words have no trained tensor;
  the small transformer also has a vocabulary table (12.6M of 15.96M on ARO).
- **Built-in structure:** parse tree and quadtree fix which parts combine; tree cost grows linearly with patches;
  linear contractions can be reordered.
- **Speed and memory:** suggestive only, not measured properly (about 45 s vs 200 s per ARO epoch with grammar text;
  the transformer at 256 patches ran out of memory at batch 128).
- **Quantum:** the model as trained cannot run on a quantum computer (nodes are not unitary). Only the existing
  Conclusion wording is supported. Quantum appears nowhere but the Conclusion.
- Not claimable: fewer parameters (matched); better spatial understanding than a transformer (the CLEVR win is
  against frozen pretrained CLIP only).

## Possible further experiments (none run, none approved)

1. CLEVR with the small transformer image tower trained from scratch. Most informative for the image side.
2. Timing and memory benchmark at equal patch counts.
3. 10% / 25% training data, and a transformer size sweep (future paper).

## Standing paper rules that apply

No seeds or error bars in the paper; name models by their towers; the draft was over length by about 12
half-page lines (author's count, 2026-12-28), so additions need cuts. The appendix needs the small models' sizes
(text: ARO 15.96M, SVO 1.65M, mostly token embedding; image: 7.13M, 8px patches, 64 patches vs the tree's 256).
