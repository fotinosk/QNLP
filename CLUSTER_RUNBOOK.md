# Cluster runbook + campaign handoff

Operational companion to `COLING_RESULTS_STATUS.md` (which is the source of
truth for *numbers*). This file is how to *run things*. Everything here was
verified by use in the 2026-10-08 session; where something is a trap, the trap
is named.

---

## 1. Getting onto the cluster

The local SSH key is rejected at `vic` directly. Route through `knuckles`:

```bash
ssh knuckles 'ssh vic <command>'
```

**Do not nest quotes** — `ssh knuckles 'ssh vic "cd /x && ls"'` fails with
`Unmatched "`. Write the script to a file and pipe it:

```bash
cat > /tmp/job.sh <<'SH'
cd /SAN/intelsys/discoviz/fotinos/QNLP || exit 1
qstat | awk 'NR>2 {print $1, $3, $5}'
SH
ssh knuckles 'ssh vic bash -s' < /tmp/job.sh
```

This is the pattern to use for everything. It survives arbitrary quoting,
heredocs and awk inside the remote script.

Filter the SSH banner out of output with:
```bash
... 2>&1 | grep -viE "^\*\* |store now|may need"
```

### Copying files up (two hops)
```bash
scp local.py knuckles:/tmp/                       # hop 1
ssh knuckles 'scp /tmp/local.py vic:/tmp/'        # hop 2
```
**Trap:** never stage two files with the same basename through `/tmp`. Syncing
`svo/run.py` and `aro_contrastive/run.py` both as `/tmp/run.py` silently
overwrote one with the other and sent 15 jobs to run the wrong experiment. Use
distinct names (`/tmp/svo_run.py`).

---

## 2. Paths and environment

| thing | value |
|---|---|
| project dir | `/SAN/intelsys/discoviz/fotinos/QNLP` |
| conda env (as a path, not `conda activate`) | `/SAN/intelsys/discoviz/envs/qnlp311` |
| cache root | `/SAN/intelsys/discoviz/fotinos/cache` |
| job logs | `<project>/job_outputs/<jobname>.o<jobid>` |
| datasets | `<project>/data/datasets/` |

`conda` is **not on PATH** on the login node. For any ad-hoc python:

```bash
cd /SAN/intelsys/discoviz/fotinos/QNLP || exit 1
export PYTHONPATH=/SAN/intelsys/discoviz/fotinos/QNLP
export PATH=/SAN/intelsys/discoviz/envs/qnlp311/bin:$PATH
export NLTK_DATA=/SAN/intelsys/discoviz/fotinos/cache/nltk_data        # wordnet/lemmatiser
export HF_HOME=/SAN/intelsys/discoviz/fotinos/cache/huggingface_cache
export HF_HUB_OFFLINE=1                                                # CLIP is cached; online check can hang
python -m qnlp.scripts....
```

Omitting `NLTK_DATA` gives `LookupError: Resource wordnet not found`.
Omitting `HF_HUB_OFFLINE` can hang on this network.

Locally (macOS) use `conda run -n qnlp python ...`.

### Two import traps
* **`AttributeError: _ARRAY_API not found` / "module compiled using NumPy 1.x"**
  appears at the top of *every* job log. It is **benign** — mixed
  numpy 2.2.6 / pyarrow in the shared env. Do not treat it as a failure, and do
  not grep for `Traceback` to decide whether a job failed (see §5).
* **Never name a scratch file after a stdlib module.** An `inspect.py` left in
  the scratchpad broke every `import polars` with a circular-import error,
  because the script's own directory is on `sys.path`.

---

## 3. Submitting jobs

Submit scripts live in `<project>/scripts/submit_*.sh` and already set every
cache path. Override config with `-v`:

```bash
qsub -N my_run_s42 -l tmem=48G \
  -v QNLP_SEED=42,SVO_ML_IMAGE_LR=0.0003,SVO_ML_TRIPLET_WEIGHT=0,RUN_NAME=my_run_s42 \
  scripts/submit_svo.sh
```

* `-N` sets the job name, which becomes the log filename. Keep it unique.
* `-l tmem=48G` overrides the script's default (SVO 32G). **ARO needs 64G** —
  it was OOM-killed at 32G (exit 137, "DataLoader worker killed").
* `RUN_NAME` is only cosmetic (MLflow / log line). `-N` is what you grep by.

### Config env-var prefixes
| prefix | goes to |
|---|---|
| `SVO_ML_*` | `qnlp/scripts/svo/config.py` |
| `ML_*` | `qnlp/scripts/aro_contrastive/config.py` |
| `IMAGE_MODEL_*` | image tower (`backbone`, `cp_rank`, `use_b1_feature_map`, `tie_nodes`, …) |
| `TEXT_MODEL_*` | text tower (`text_backbone` = `discocat` \| `clip`) |
| `QNLP_SEED` | `qnlp/utils/seeding.py` |
| `SVO_PREP_*` | `qnlp/scripts/svo/prepare_datasets.py` |
| `SVO_AUG_*` | `qnlp/scripts/svo/build_augmented_train.py` |
| `REF_*` | `qnlp/scripts/svo/build_reference_dataset.py` |
| `ABL_*` | `qnlp/discoviz/diagnostic/image_ablation.py` |

House rule (user instruction): a new submit script is a **verbatim copy** of an
existing `scripts/submit_*.sh` with only the final module line changed. No
condensed env blocks, no heredoc variants.

### ALWAYS guard the script identity before a batch
Both `run.py` files carry the same checkpoint patch, so checking for that patch
cannot tell them apart. Check content:

```bash
grep -q 'EXPERIMENT_NAME = "svo_probes"' qnlp/scripts/svo/run.py || { echo abort; exit 1; }
grep -q "FINAL RESULTS" qnlp/scripts/svo/run.py && { echo "this is the ARO script"; exit 1; }
```

---

## 4. Monitoring

```bash
qstat | awk 'NR>2 {print $1, $3, $5}'   # $1=jobid  $3=name(truncated to 10 chars!)  $5=state
```

States: `qw` queued, `r` running, `Eqw` **stalled**.

`Eqw` is common on this cluster (a node comes up without the `/SAN` mount) and
clears by re-queueing — it is not a code failure:

```bash
for j in $(qstat | awk 'NR>2 && $5 ~ /E/ {print $1}' | sort -u); do qmod -cj $j; done
```

A background watchdog that clears stalls and reports every 5 min:

```bash
for i in $(seq 1 200); do
  bad=$(qstat | awk 'NR>2 && $5 ~ /E/ {print $1}' | sort -u)
  [ -n "$bad" ] && for j in $bad; do qmod -cj $j; done
  n=$(qstat | awk 'NR>2 && $3 ~ /^myprefix/' | wc -l)
  echo "$(date +%H:%M) outstanding: $n"; [ "$n" -eq 0 ] && break; sleep 300
done
```
Note `$3` is truncated to 10 characters, so match on a short prefix.

`qdel <id> ...` cancels. Cancelling a whole batch: `qdel 7500370 7500371 ...`.

---

## 5. Reading results out of logs

### THE standing rule
**Resolve everything by job id, never by job name.** Cancelled and relaunched
batches share job names; `ls job_outputs/<name>.o* | head -1` picks an
arbitrary one. This caused a false "checkpoints don't round-trip" alarm once
already. Always `job_outputs/*.o$ID`.

### Determining success
Do **not** grep for `Traceback` or `Error` — the benign numpy warning contains
both. Use:
```bash
grep -q "Job finished successfully" "$f" && echo ok
grep -q "Job FAILED" "$f" && echo failed
```
A job absent from `qstat` with neither marker died hard (OOM: look for
`exit code 137` / `killed by signal`).

### The parsers that actually work
These were debugged against real logs; earlier versions silently matched
nothing or matched the learning rate.

```bash
# best validation so far (per-epoch, computed in memory — valid even if the
# final test eval is suspect)
grep -oE "Epoch [0-9]+ val: \{[^}]*\}" "$f" \
  | grep -oE "'hard_neg_acc': [0-9.]+" | grep -oE "[0-9.]+" | sort -g | tail -1

# SVO-Probes overall (test)
sed -n '/SVO-Probes (hard-neg/,/SVO-Swap/p' "$f" | awk '$0 ~ /overall/ {print $NF}' | tail -1

# SVO-Swap   (report block prints "  acc      : 0.7684  evaluated=95")
sed -n '/SVO-Swap (hard-neg/,$p' "$f" | grep -oE "acc *: [0-9.]+" | head -1 | grep -oE "[0-9.]+$"

# ARO attribution / relation
sed -n '/ARO (hard-neg/,/----/p' "$f" | awk '$0 ~ /attribution|relation/ {print $1, $NF}'

# config / size of a run
grep -oE "(n_symbols|text_model_params|image_model_params): [0-9]+" "$f" | sort -u
grep -oE "(image_lr|triplet_weight|batch_size|dataset_suffix): ?[^ ,}]+" "$f" | sort -u
```

### Checkpoint-collision check (defect is fixed; keep the check)
`svo/run.py` used to name its checkpoint dir from a second-resolution timestamp
only, so batch-submitted jobs shared one `best_model.pt` and reloaded each
other's weights — silently, when shapes matched. Fixed by appending `JOB_ID`.
To verify a batch is clean:
```bash
for id in <ids>; do f=$(ls job_outputs/*.o$id|head -1); grep -m1 -oE "checkpoints/svo_probes/[0-9_a-z-]+/" "$f"; done \
  | sort | uniq -c | awk '$1>1'     # any output = collision, those test numbers are void
```
Per-epoch *validation* is unaffected by a collision; only the final test eval is.

---

## 6. Datasets

In `data/datasets/`, as `svo_{train,val,test}_probes<SUFFIX>.parquet` plus
`svo_swap_eval<SUFFIX>.parquet`. Training reads the **`_probes`** files for all
three splits (`run.py:226-228`); the train-shape `svo_train<SUFFIX>.parquet` is
not used by the trainer.

| suffix | what it is | use for |
|---|---|---|
| `_e1_refdata` | **DisCoCLIP's own CSVs**, 5,286/1,849/1,848, swap 95 rows | **every number quoted against Compact** |
| `_r2 _r10 _r25 _r50 _r100 _r150` | their val/test **byte-identical**, train grown from our atlas at that word-freq threshold (5,860 → 14,612 rows) | labelled data-scale rows only |
| `_aug*` | same idea but built **before** the LMDB recovery fix — row counts ~25% low | nothing; superseded by `_r*` |
| `_thresh150_lemmafix_rowsplit` | our old split, **83.9% test-image overlap** | nothing — this produced the withdrawn 91.71 |
| `_thresh*_lemmafix` (grouped) | our strict split, 0% overlap, 2,857 train | rigour-only, never comparable to Compact |

### Overlap, defined
```
test-image overlap = |{test positive images} ∩ {train positive images}| / |{test positive images}|
test-pair  overlap = |{test (caption, pos image)}  ∩ {train …}|          / |{test pairs}|
```
Image-level, deduplicated, matched on **basename** (the two sources use
different directory prefixes), **positive image only**. The two measures nearly
coincide (51.6% vs 51.1%) because each positive image carries essentially one
caption here — so "51.6% overlap" means about half the test rows are effectively
duplicated training rows. Their split is 51.6%; ours was 83.9%.

### Rebuilding a data-scale variant
```bash
SVO_AUG_WORD_FREQ_THRESHOLD=25 SVO_AUG_OUTPUT_SUFFIX=_r25 \
  python -m qnlp.scripts.svo.build_augmented_train
```
It copies their val/test/swap byte-identical, screens every added row against
their eval positive images, eval negative images, eval captions and their train
(caption, image) pairs, and **re-measures** overlap — the two `AUDIT` lines in
its log must agree, or the added rows introduced new test contact.
`SVO_AUG_RECOVER_LOST=true` (default) re-attaches 4,889 atlas rows whose CCG
diagrams the LMDB has lost but which are still stored in the old `thresh*`
parquets, restoring the pool to 22,671.

---

## 7. Where the campaign stands

Read `COLING_RESULTS_STATUS.md` first — §1 citable numbers, §3 figures that are
withdrawn, §4/§4b what is pending.

**Best SVO so far:** `image_lr 3e-4, triplet_weight 0, batch 64, cp_rank 128`,
B1 feature map on, no alignment head, their data — **73.94 ±0.23 overall /
80.35 ±4.97 swap** (3 seeds). Compact is 83.55 / 93.68.

**Levers already closed:**
* Optimisation — swept; `triplet_weight 0` beats 40000 everywhere (+2.7 pts).
* Capacity *reduction* — `cp_rank` 32/64, node tying: all hurt.
* Data scale / word-freq threshold — curve is flat across 5,286 → 14,612 rows.
  Mechanism: a looser filter adds rare words faster than rows, so rows-per-symbol
  falls 31.7 → 5.2 while text params rise 1.66M → 34.7M.
* Wider bond dim — previously tested, does not help (do not re-suggest).

**Structural finding not yet exploited:** `svo/step.py:47` — the SVO step feeds
**one caption against two images**. There is no caption-side hard negative in
the loss, so SVO-Swap (one image, two captions) has never been trained for. The
model's `forward` already accepts two captions (that is how ARO works), so
adding a text-side triplet is a loss change, not an architecture change. Blocker
is data: `build_svo_swap.py`'s subj↔object swap keeps only human/animal
subjects, which yields ~5% of rows. A yield probe on the train split was
running at handoff (`/tmp/yp/yield_probe.py`).

**In flight (job ids):**
| jobs | arm | what it decides |
|---|---|---|
| 7500370-77 | `a1_alignhead a2_mlphead a3_trilingated a4_born a5_aggmax a6_agglse a7_imganchor a8_nownorm` | architectural screen, 1 seed, promote winners to 3 seeds |
| 7500362-67 | `oldcfg` / `tw100` | was the old 91.71 the leaky split or the config? `oldcfg` tracking ~0.71 val vs g1's 0.76 → split |
| 7500349-54 | `_r*` threshold curve | data scale; flat so far |
| 7500274 | ARO seed 42 | confirms the 77.63/60.41 in the paper table |

**Decision rule for the screen:** select on best validation, promote anything
beating 0.7634 to 3 seeds on `_e1_refdata`, then run the winner on ARO **and**
on TTN+CLIP text so the final table is coherent (user instruction: only the
final architecture goes to ARO, not the intermediates).

**Comparability constraint:** `aro_contrastive/config.py` has **no `score_head`
knob** and defaults `use_alignment_head=True` (our ARO runs forced it False). So
if `a3`-`a6` (region-structured heads) win on SVO, they must be ported to
`aro_contrastive` before an ARO number can be quoted. The projection-head arms
(`a1`, `a2`) port for free.

---

## 8. Standing rules earned the hard way

1. Resolve checkpoints and logs **by job id**, never by job name.
2. Guard a synced script by a marker **unique to it**, not by a shared patch.
3. Never stage two same-named files through one scratch path.
4. `Traceback` in a log does not mean failure — check for the explicit markers.
5. Validation metrics survive a checkpoint collision; test metrics do not.
6. Re-measure leakage on every data build; never assume a screen worked.
7. SVO-Swap is 95 items — 1 item = 1.05 points. Differences under ~5 points
   there are noise. It is **not** leakage-immune: it is vulnerable to
   (image, caption) pair leakage exactly as the image side is.
8. Never name a scratch file after a stdlib module.
