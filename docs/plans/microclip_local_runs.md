# Plan: trainable small-CLIP text control, run locally (2026-12-28)

Status: code written and smoke-tested; **no training run has been done**. Handoff to a fresh context.
Read `CLAUDE.md` first. Follow its rules (conda env `qnlp`, Edit tool, no compiling the paper, no commits unless asked, no codenames in user-facing text).

## 1. Why

The paper currently has a placeholder "MicroCLIP" row (intro, `sections/vl_tasks.tex` red notes, `tables/vl.tex` row with 50.85 / 51.05 / `???`).
Those numbers come from another group's code (Limbäck-Stokin et al., DMR 2026), which the author is still waiting for.
The author decided (2026-12-28): **we run our own and replace every MicroCLIP reference with it.** Cluster access is gone, so all runs are **local** (Apple M3 Pro, 19 GB, MPS, no CUDA).

It also answers the blind-review gap "no trainable-transformer text control" (`docs/analysis/blind_review_2026-12-27.md`).

## 2. What to run

Train and evaluate **separately on ARO and on SVO-Probes** (plus SVO-Swap from the SVO checkpoint).

Priority order, set by the author:
1. **TTN image + small trainable CLIP text** (do this first).
2. Small trainable CLIP image + DisCoCat text (only if time).
3. Small trainable CLIP image + small trainable CLIP text (only if time).

Only option 1 is implemented. Options 2 and 3 need a new small trainable image tower; none exists. `IMAGE_MODEL_IMAGE_BACKBONE=clip` is the frozen pretrained CLIP, which is not what is wanted.

## 3. Parameter matching (author's requirement)

The small text tower must be matched **per benchmark** to that benchmark's DisCoCat text tower, because those differ.

| Benchmark | DisCoCat text tower | Small CLIP text tower | Env settings |
|---|---|---|---|
| ARO | 15.93M | 15,958,784 | `TEXT_MODEL_MICRO_WIDTH=256 TEXT_MODEL_MICRO_LAYERS=4 TEXT_MODEL_MICRO_HEADS=8` |
| SVO-Probes | 1,656,832 (167 symbols, `_e1_refdata`) | 1,650,784 | `TEXT_MODEL_MICRO_WIDTH=32 TEXT_MODEL_MICRO_LAYERS=4 TEXT_MODEL_MICRO_HEADS=2` |

- Counts for the small tower were measured with `CLIPTextModelWithProjection`, vocab 49,408, FFN = 4 x width, projection 512.
- **15.93M for ARO is verified (2026-12-28)**: 2,719 unique symbols in `data/datasets/aro_{train,val,test}.parquet`, sum of the product of symbol sizes = 15,930,368 (bond 10, embedding 512). This counts the symbol tensors only; the logged `text_model_params` may add small extras.
- The embedding dominates: 1.58M of 1.65M (SVO) and 12.6M of 15.96M (ARO) are the token embedding. State this in the appendix; do not let "parameter-matched" imply the layers carry the weight.
- The default in `TextModelSettings` is width 32 / 2 layers / 2 heads (the supervisor's MicroCLIP description). It is wrong for ARO. Always set the three env vars explicitly.

## 4. Done so far

- `qnlp/discoviz/models/clip_text_model.py`: added `MicroCLIPTextModel` (random-init, trainable, CLIP BPE tokenizer, EOS pooling, linear projection to `embedding_dim`, unit-norm output). Added `TEXT_MODEL_TEXT_BACKBONE=micro` to `build_text_model`, settings `micro_width/layers/heads`, and `caption_compiled_columns` treats `micro` like `clip` (raw text passthrough).
- Smoke test passed (script was in the scratchpad, not the repo): forward gives `[B,512]` unit vectors, all 37 parameter tensors receive gradient, ruff check and format clean.
- Uncommitted. `git status` shows this file modified.

## 4b. Checks run on 2026-12-28 (result: the data is NOT ready for a raw-text tower)

- **ARO parquets lack the raw text.** `data/datasets/aro_{train,val,test}.parquet` (36,585 / 8,000 / 8,088 rows) have only `sample_id, local_image_path, true_diagram, true_symbols, false_diagram, false_symbols, true_path, false_path`. The raw-text path reads `true_processed_text` and `false_processed_text` (`_compiled_columns()` in `qnlp/scripts/aro_contrastive/run.py`; the columns are produced by `qnlp/core/data_engine/dataset_creator/strategies/contrastive_pair.py`). They are missing locally, so `micro` (and `clip`) cannot train on these files as they are.
- **The text is recoverable only with work.** `data/aro/processed/combined/{train,val,test}_processed_512.jsonl` hold `caption, diagram, symbols` but no `sample_id`, and have different row counts (56,452 / 14,028 / 13,948). No direct join exists. Options: (a) match each parquet row to a jsonl row by exact `symbols` string (unverified, may be ambiguous), or (b) regenerate the ARO contrastive-pair parquets from `data/aro/raw` with the dataset-creation scripts (`scripts/submit_aro_create_dataset.sh`; read it, do not write a new submit script; check whether lambeq/CCG compilation is needed, it should not be if only the text columns are wanted). The text must be the same lemmatised `processed_text` the DisCoCat tower was trained on, so both towers see the same captions; check `lemmatize_step.py`.
- **SVO parquets are absent locally.** `run.py` reads `svo_{train,val,test}_probes{suffix}.parquet` and `svo_swap_eval{suffix}.parquet` from `data/datasets/`; none exist. Only the CSVs exist: `data/svo/discoclip_reference/{train,val,test}.csv` (5,287 / 1,849 / 1,848 data rows by pandas; the paper says 5,286 training pairs, a one-row difference not yet explained; columns `sentence, corrected_sentence, pos_triplet, neg_triplet, pos_url, neg_url, pos_image_id, neg_image_id, subj_neg, verb_neg, obj_neg, subj, verb, obj`) and `svo_probes_swapped.csv` (95 rows, adds `swapped_sentence`). Images are in `data/svo/raw/images`. A parquet builder for the raw-text path is needed; see `scripts/submit_svo_e1_build.sh` and `submit_svo_prep_variant.sh` for how the cluster built them.
- **SVO env prefix is `SVO_ML_`** (`qnlp/scripts/svo/config.py`), ARO is `ML_`. The SVO config defaults are batch 128, image lr 5e-5, triplet 40,000, `use_alignment_head=False`; the paper's SVO column (batch 64, image lr 3e-4, triplet 0) must be set explicitly. Read `scripts/submit_svo.sh` for the rest.
- **SVO-Swap:** the swap file has raw `sentence` / `swapped_sentence`, so the raw-text path can evaluate it once the swap parquet is built.
- **Not yet checked:** whether `evaluate_svo`, `evaluate_aro` and the Winoground/SugarCREPE evaluators work with a raw-text tower. `run.py` wraps them in `_guard` so a failure there does not stop the ARO numbers. Winoground and SugarCREPE are not needed for the paper; the ARO and SVO evaluations are.

## 5. To do, in order

1. **Build raw-text data for both benchmarks** (see section 4b). This is now the first blocker; do it before timing.
2. **Check that evaluation works with a raw-text tower.** `qnlp/scripts/aro_contrastive/reeval_checkpoint.py` mentions a past crash in the Winoground evaluation for `text_backbone=clip`; `run.py` has a guard. Make sure the `micro` backbone takes the same guarded path. Also check SVO's `SVOHardNegStep`, `evaluate.py` and the SVO-Swap evaluation for the same issue.
3. **Time it.** Run ~20 training steps on each benchmark with the matched configs and report seconds per step on MPS. Use `MLFLOW_DISABLED=true MLFLOW_RUN_NAME=...`. Write checkpoints to the scratchpad, not the repo. Check `get_device()` actually picks MPS. Estimate full-run time (patience 10, max 100 epochs) and tell the author before launching.
4. **Settings.** Use the same image-side settings as the paper's runs: ARO batch 128, image lr 5e-5, triplet weight 40,000; SVO batch 64, image lr 3e-4, triplet 0 (see `paper/next/tables/hparams.tex`; **SVO env-var names and prefix `SVO_ML_` are unverified**, read `qnlp/scripts/svo/config.py`). Text lr for the transformer may need a different value than the DisCoCat tower's 1e-3; if so run a small sweep (two or three values), and say so in the appendix. The author's rule: per-benchmark settings may differ, as they did for DisCoCLIP.
5. **Image tower settings.** The paper's tower needs `IMAGE_MODEL_USE_B1_FEATURE_MAP=true IMAGE_MODEL_CP_RANK=128` (7,103,126 parameters). Confirm the rest of the image env from `scripts/submit_aro_contrastive.sh` and the SVO submit script. Copy their environment values, but run directly with `conda run -n qnlp python -m qnlp.scripts.aro_contrastive.run`. Do **not** write new cluster submit scripts.
6. **Run** ARO, then SVO. Seed: record it. Report the test hard-negative accuracy (ARO attribute and relation separately; SVO overall, per negative type, and SVO-Swap, 95 items).
7. **Record.** Add a dated entry to `docs/RESULTS.md` and the "Current state" block of `docs/PAPER_STATE.md`. Add a `paper/claims.md` row for every number that will enter the paper (run id or checkpoint path, seed, parameter counts).

## 6. Paper changes after the numbers exist (only when the author says "write it")

Everything MicroCLIP in `paper/next/` becomes our own model, described by its towers ("TTN image + small CLIP text"; do not use codenames).
- `sections/intro.tex`: the red sentence with `Quclip` and `???`. Replace with our result. Remove the claim "parameter-matched to our model" unless it is true after step 3 above.
- `sections/vl_tasks.tex`: Setup paragraph (the MicroCLIP definition; its `\cite{discoclip}` is wrong anyway), red notes, and the Results sentence "significantly outperforms MicroCLIP ... order of magnitude fewer parameters" (wrong: do not claim significance; the small tower is matched in parameters, not larger).
- `tables/vl.tex`: replace the MicroCLIP row; the `50.85 / 51.05` figures belong to the other group's models and must not be reported as ours.
- `custom.bib`: the `Quclip` key is undefined. If the DMR paper is no longer cited, nothing to add. If it is cited, note the title contains "Quantum", which conflicts with the "no quantum outside the Conclusion" rule: ask the author.
- Appendix: add the matched parameter counts and where the parameters sit (embedding vs layers), the text lr sweep if any, and the SVO-Swap numbers.
- The paper is over length by about 12 half-page lines (author's count, 2026-12-28), so each added sentence needs a cut elsewhere. Candidates already identified: image-tower implementation details to the appendix (~40 words), repeated training-pair counts in the Conclusion (~12), the "gain over a full CLIP model" sentence in `discussion.tex` (~30).

## 7. Risks to tell the author

- The result may not be chance. ARO can be partly solved from text alone; a trainable transformer with the TTN image tower may land near our grammar-tower numbers. Report either outcome. If close, the claim that the grammar tower drives the ARO gain weakens.
- ARO is image-blind (blank image 68.60 vs 68.62), so a text-only gain is expected to carry over to this control.
- Local compute is the unknown. The cluster took about 12 h for a 100-epoch ARO run with this image tower.
- The deadline is ARR, 4 Jan 2027.
