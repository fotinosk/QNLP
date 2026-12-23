# paper/

Each subfolder is a **self-contained Overleaf project**. Zip the folder (not the repo) and upload it.
Nothing may reference `../`, so figures, style files and bibliographies are copied into each project.
Duplication is intended.

| folder | what it is | Overleaf main file |
|---|---|---|
| `next/` | working draft for the next submission, split into `sections/` and `tables/` | `main.tex` |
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

## Rules

- A change to a number goes in `tables/` or `sections/` **and** in `claims.md`.
- Figures used by a project live in that project's `figures/`. If two projects need the same figure, copy it.
- Switching venue: copy the new style files into `next/`, change the `\usepackage` line in `main.tex`. Keep the old style files in `submissions/<venue>/`.
- Build artefacts (`*.aux`, `*.bbl`, `*.pdf`, `_minted/`) are gitignored. Overleaf builds; nothing is compiled locally.
- Once a version is submitted, copy `next/` to `submissions/<venue><year>/` and do not touch it again.
