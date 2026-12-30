# CLAUDE.md — start here

Master's thesis project (UCL, Fotinos Kyriakides; supervisor Mehrnoosh Sadrzadeh).
**Fully tensorial vision–language model**: a DisCoCat/CCG text tower and a quadtree
tree-tensor-network (TTN) image tower, trained jointly from scratch with a contrastive
loss, compared against DisCoCLIP (CCG text tower + frozen CLIP image tower).
All experiments of record run on the UCL cluster; this laptop is for code, analysis and writing.

Paper status: a COLING 2027 short paper (4 pp) was **desk-rejected**. The reason is not
recorded anywhere in the repo — ask the user. The next venue is not yet decided.

## Read order for a fresh context (about 15 minutes)

1. This file.
2. `docs/PROJECT_CONTEXT.md` — what the models are, what was measured, what is closed, where the code is.
3. `docs/PAPER_STATE.md` — what the paper claims, where each number comes from, known problems, what to do next.
4. `docs/RESULTS.md` — **source of truth for every citable number.**
5. `docs/CLUSTER_RUNBOOK.md` — before touching the cluster.
6. `docs/NEXT_STEPS.md` — what the author is doing now and the ACL 2027 deadline.

Everything else is a log or a plan. Look in `docs/PROJECT_CONTEXT.md` §8 for the document map and
which ones are stale. **Do not quote numbers from chronological logs** (`docs/logs/coling_run_log.md`,
`docs/logs/acl_results_log.md`, `docs/logs/svo_experiments.md`, `docs/plans/paper_experiments_plan.md`); they contain withdrawn figures.

## Standing rules (from the user; they were earned by mistakes)

**Workflow**
- Run Python as `conda run -n qnlp python ...`. The base env lacks torch, polars, lambeq.
- Paper is written in Overleaf. **Never compile it** (no pdflatex/bibtex/latexmk). Edit files under `paper/next/`
  only when the user says "write it". Default is to draft in chat and wait. Never write paper files into the scratchpad.
- Do not commit or push unless asked. Many files are uncommitted (see `git status`); the last commit is old.
- New cluster submit scripts are a **verbatim copy** of an existing `scripts/submit_*.sh`
  (`scripts/submit_sugarcrepe_full_prep.sh` is a short template). No condensed env blocks, no heredoc variants.
- Cluster: SSH goes through `knuckles` (`ssh knuckles 'ssh vic bash -s' < script.sh`). Details and traps in `docs/CLUSTER_RUNBOOK.md`.

## Repo layout

```
paper/    Overleaf projects, each self-contained and uploadable as a zip (see paper/README.md)
  next/ working draft (sections/, tables/, figures/)   submissions/ frozen as-submitted   thesis/   claims.md
docs/     RESULTS.md (numbers), CLUSTER_RUNBOOK.md, PROJECT_CONTEXT.md, PAPER_STATE.md, README.md (index)
  logs/ (chronological; never quote)   plans/ (historical)   analysis/   legacy/llm/ (quantum/COCO era)
qnlp/     code      scripts/  SGE submit scripts      data/ results/ (mostly gitignored)
```

Every number in `paper/next/` must have a row in `paper/claims.md`. Paper projects must not reference `../`.

**Chat with the user**
- Be concise and factual. Lead with the answer or finding. No filler, no recaps of what the user already knows, no speculation presented as fact.
- Mark anything unverified as unverified. Ask only when blocked on a decision that is the user's to make.

**LaTeX and paper prose**
- Match the user's own writing style. Before drafting, read their existing prose in `paper/next/sections/` (and `paper/thesis/main-handrolled.tex` for longer-form) and imitate it: sentence length, vocabulary, how claims are introduced, citation habits (`\citep`), and number formatting (e.g. `7.6\%`, `$\otimes$` for tower pairs).
- Do not impose a house style of your own. If unsure how the user would phrase something, show a short draft in chat first.

**Writing**
- Name models by their towers, never by codename. Say "TTN image + grammar text", not "M2".
  (Repo docs use M1/M2/M3 and E1–E4; the glossary in `docs/PROJECT_CONTEXT.md` §1 maps them.)
- Plain short sentences. Explain the mechanism instead of hedging. No aphorisms.
- Do not mention failed side-experiments the paper does not report (row augmentation, repeated sampling, etc.).
- Never explain a result away by "too few seeds". Report seeds and error bars, but do not use them as the verdict.
- Do flag withdrawn or unsupported numbers. That is wanted.

**Frozen:** `paper/thesis/` and `paper/submissions/` are never edited (author's decision, 2026-12-23). Thesis-sourced numbers are cited as they stand.

**Paper scope (COLING framing; check with the user whether it carries over to the next venue)**
- Never mention: quantum (except the Conclusion), COCO (except the Limitations scale paragraph),
  our own training of DisCoCLIP ("our reproduction" rows are not published), synthetic shapes, `classical_bare`.
- Non-linear contractions: allowed in the Discussion only (gated GELU), with the controlled comparison from the thesis.
- No error bars in tables, point estimates only, because VLM runs are single-run. Do not call small gaps wins or losses.
- **The paper never mentions seeds** (no seed counts, "single seed", "mean of N", or error bars) — a deliberate choice by the author, 2026-12-23. Seed provenance lives in `paper/claims.md` and `docs/RESULTS.md`, not in the paper. Any new number must be consistent in kind with the existing ones, and a number is replaced only if its run is identified beyond doubt and it is a clear improvement.

**Next paper draft (decisions, 2026-12-30)**
- Framing in two steps: TTN vs frozen CLIP image tower (with grammar text), then fully tensorial vs fully transformer.
- The paper does not mention that ARO can be solved without the image. It therefore must not use ARO as evidence of image understanding or image–text alignment.
- The paper does not mention the SVO train/test overlap in DisCoCLIP's split: it is inherited and the same for all models.
- Quantum material may appear in the Conclusion and Appendix (parameter-count estimate, labelled as untrained).

**Experiments**
- Wider bond dimension was tried and does not help. Do not suggest it.
- Prefer training from scratch to transfer learning unless there is concrete evidence for warm-starting.
- SVO is reported under the reference's row-split protocol (`SVO_PREP_SPLIT_MODE=row`, or better, DisCoCLIP's own released CSVs, suffix `_e1_refdata`) so it is comparable to DisCoCLIP.
- Resolve cluster logs and checkpoints by **job id**, never by job name. Guard synced scripts by content, not by name.
- `Traceback` in a cluster log does not mean failure (benign numpy/pyarrow warning). Look for `Job finished successfully` / `Job FAILED`.

## Memory

Per-user auto-memory lives in `~/.claude/projects/-Users-fotinoskyriakides-Desktop-Dev-qnlp/memory/`
and is not in the repo. The rules above are the repo-visible copy. If you learn a new durable rule, add it here too.

## Keeping this documentation alive

When a result lands: update `docs/RESULTS.md` (numbers) and the "Current state" block at the top of
`docs/PAPER_STATE.md`. When a decision is made: add it to the rules above. Date every entry.
