# Next steps — ACL 2027 short paper (ARR, deadline 4 Jan 2027)

Last updated 2026-12-23. Agreed with the supervisor (their guidance, then the author's reply).
Working draft: `paper/next/` (supervisor's Overleaf version of 2026-12-23). Requirements: ARR/ACL call, 4 pages, Limitations required and uncounted.

## Decisions already taken
- Venue: ACL 2027 main conference, short paper, submitted through ARR. Findings and workshop commitment are the fallback.
- ARO training set is **36,585 rows** (val 8,000, test 8,088). Make this consistent throughout the paper ("about 37,000" is the rounded form already used).
- The two MNIST figures come from different models and the paper will say so. 98.9% is the VLM tower; 97.2% is the other configuration.
  Provenance in the repo: both are arms of one MNIST run (jobs 7491351–52, Oct 2026): 98.88% fixed feature map, CP rank 128; 97.17% learned bilinear embedding, CP rank 32.
- AI-assisted adversarial review of the paper before submission: yes.

## The author's steps
1. **Consistency pass.** Go over the whole paper and check every number, term and cross-reference is correct and consistent. Ask Claude to do the same pass independently.
   - Check numbers against `docs/RESULTS.md`; record each in `paper/claims.md`.
2. ~~MNIST clarification~~ **Done 2026-12-23** in `paper/next/sections/limitations.tex`: the 97.2% is the learned embedding at CP rank 32, the 98.9% the fixed feature map at CP rank 128.
3. **Cut length.** The paper is a couple of sentences over the 4-page limit.
4. **Adversarial review.** Set up and run a human-in-the-loop process: one agent scrutinises the paper, another defends it, the author decides what is actionable.

## Additional action (adopted 2026-12-23)
5. ~~Fix the SVO column of the hyperparameter table~~ **Done 2026-12-23**: image lr 3e-4, batch 64 (selected config, `docs/RESULTS.md` §1b). Job 7501001's log not re-read.
6. ~~ARO/SVO training-set sizes consistent~~ **Done 2026-12-23**: "about 37,000 training pairs" (ARO, 36,585 rows) and "5,286 training pairs" (SVO) in every active mention.

## Standing decisions
- **Past papers are frozen.** `paper/thesis/` and `paper/submissions/` are never edited. Numbers whose only source is the thesis (binding probe, gated GELU, CLIP-geometry values) are cited from it as is; no results file is needed and no further check is planned.
- **No seeds in the paper.** Not stated anywhere in the text or tables; point estimates only. Seed provenance is kept in `paper/claims.md` only.
- **Existing numbers stay unless a replacement is traced to one identified run beyond doubt, is a clear improvement, and is consistent with the rest of the paper.** The mirror-row update (56.31 → 57.65) failed this test: the job logs could not be read (cluster host-key warning on `knuckles`) and it is the same experiment with one more seed. Known basis mismatches in the table (ours is a single Step 1 run, the mirror a Wave B run; the SVO rows use different training sets) are recorded in `paper/claims.md`, not fixed.

## Notes (not actions yet)
- **ARR resubmission status.** The COLING version was desk-rejected and the reason is not recorded in the repo. If it went through ARR, the previous submission must be linked or the new one is desk-rejected. Keep this in mind; check before submitting.
- **Gap: ARO is passable without the image.** The Discussion uses ARO success as evidence of successful alignment ("Recall that the model did well in ARO"). A blank image scores the same on ARO (68.60 → 68.62), so ARO cannot show alignment. Open point in the argument; decide how to handle it.

## Decided not to pursue now
Headline-number choice (single seed vs mean) and the SVO-explanation rewrite: the SVO headline comes from the 5,286 raw rows processed into a larger training set, and the author is keeping it as is. All ACL logistics (service contributor, OpenReview profiles, template swap, checklist), the mirror-row update, the split-overlap disclosure, the Limitations relocation, adversarial-review seeding, length-cut candidates and the dated schedule: deferred while the author writes the paper.
