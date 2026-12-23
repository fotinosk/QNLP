# paper/

Each subfolder is a **self-contained Overleaf project**. Zip the folder (not the repo) and upload it.
Nothing may reference `../`, so figures, style files and bibliographies are copied into each project.
Duplication is intended.

| folder | what it is | Overleaf main file |
|---|---|---|
| `next/` | working draft for ACL Jan 2027 (ARR, short paper, 4 pages), split into `sections/` and `tables/` | `main.tex` |
| `submissions/coling2027/` | the paper as submitted to COLING 2027 (desk-rejected). Frozen. Do not edit | `acl_latex.tex` |
| `thesis/` | MSc thesis (quantum-heavy; predates the DisCoCLIP comparison) | `main-handrolled.tex` (newer, 24 Aug) or `main.tex`; needs `-shell-escape` for `minted` (Overleaf: Menu → Settings) |
| `claims.md` | every number in the paper → job id → source file. Not part of any Overleaf project | — |

## Layout of `next/`

```
main.tex            preamble, title, abstract, \input of every section
sections/           intro, text_tower, image_tower, alignment, image_tasks, vl_tasks,
                    discussion, conclusion, limitations, appendix
tables/             one file per table (hparams, svo_subsets, vision, vl); labels unchanged
figures/            empty. Figure 1 (two contraction trees) is not drawn yet
acl.sty acl_natbib.bst custom.bib
```

`next/` was produced mechanically from the submitted `acl_latex.tex`; the text is unchanged
(checked by re-expanding every `\input` and comparing to the original).

## Syncing with Overleaf

Overleaf is where the supervisor and you edit. To pull their changes into the repo:
1. Download the project zip, unzip it anywhere (e.g. `paper/_download/`).
2. `python3 paper/tools/split_overleaf.py paper/_download --dst paper/next` re-splits it into `sections/` and `tables/`
   and verifies the text is unchanged. It replaces `sections/` and `tables/`.
3. Delete the download. To push to Overleaf, zip `paper/next/` (not the repo).
Last sync: 2026-12-23 (supervisor's version: new title, abstract, intro, discussion, conclusion).

## Rules

- A change to a number goes in `tables/` or `sections/` **and** in `claims.md`.
- Figures used by a project live in that project's `figures/`. If two projects need the same figure, copy it.
- Switching venue: copy the new style files into `next/`, change the `\usepackage` line in `main.tex`. Keep the old style files in `submissions/<venue>/`.
- Build artefacts (`*.aux`, `*.bbl`, `*.pdf`, `_minted/`) are gitignored. Overleaf builds; nothing is compiled locally.
- Once a version is submitted, copy `next/` to `submissions/<venue><year>/` and do not touch it again.
