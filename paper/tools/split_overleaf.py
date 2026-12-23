"""Split a single-file ACL paper (as downloaded from Overleaf) into paper/next-style sections and tables.

Usage:
    python3 paper/tools/split_overleaf.py <downloaded_dir> [--dst paper/next] [--tex acl_latex.tex]

- Writes main.tex (preamble + abstract + \\input lines), sections/*.tex, tables/*.tex, copies acl.sty,
  acl_natbib.bst and custom.bib from the source dir. Existing sections/ and tables/ in dst are replaced.
- Splits on top-level \\section lines. Expects 9 body sections (intro, text_tower, image_tower, alignment,
  image_tasks, vl_tasks, discussion, conclusion, limitations) before \\bibliography, then \\appendix.
  If the section count changes, edit NAMES below.
- Verifies that re-expanding every \\input reproduces the source text (whitespace-insensitive) and exits
  non-zero otherwise. Does not touch the text.
"""

import argparse
import os
import re
import shutil
import sys

NAMES = [
    "intro",
    "text_tower",
    "image_tower",
    "alignment",
    "image_tasks",
    "vl_tasks",
    "discussion",
    "conclusion",
    "limitations",
]

ap = argparse.ArgumentParser()
ap.add_argument("srcdir")
ap.add_argument("--dst", default="paper/next")
ap.add_argument("--tex", default="acl_latex.tex")
a = ap.parse_args()
src, dst = os.path.join(a.srcdir, a.tex), a.dst
L = open(src).read().split("\n")
for d in ("sections", "tables"):
    shutil.rmtree(f"{dst}/{d}", ignore_errors=True)
    os.makedirs(f"{dst}/{d}")
os.makedirs(f"{dst}/figures", exist_ok=True)
for f in ["acl.sty", "acl_natbib.bst", "custom.bib"]:
    if os.path.exists(f"{a.srcdir}/{f}"):
        shutil.copy(f"{a.srcdir}/{f}", f"{dst}/{f}")


def idx(pred):
    for i, l in enumerate(L):
        if pred(l):
            return i
    sys.exit("marker not found")


sec = [i for i, l in enumerate(L) if l.startswith("\\section")]
bib = idx(lambda l: l.startswith("\\bibliography{"))
app = idx(lambda l: l.strip() == "\\appendix")
end = idx(lambda l: l.strip() == "\\end{document}")
body = [i for i in sec if i < bib]
if len(body) != len(NAMES):
    sys.exit(f"found {len(body)} body sections, expected {len(NAMES)}: edit NAMES")


def extract_tables(text):
    def rep(m):
        t = m.group(0)
        lab = re.search(r"\\label\{tab:([^}]+)\}", t)
        name = re.sub(r"[^a-z0-9_]", "_", lab.group(1).lower())
        open(f"{dst}/tables/{name}.tex", "w").write(t + "\n")
        return f"\\input{{tables/{name}}}"

    return re.sub(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", rep, text, flags=re.S)


out = L[: body[0]]
for n, (s, e) in zip(NAMES, zip(body, body[1:] + [bib])):
    open(f"{dst}/sections/{n}.tex", "w").write(extract_tables("\n".join(L[s:e])).rstrip("\n") + "\n")
    out += [f"\\input{{sections/{n}}}", ""]
out += L[bib : app + 1]
open(f"{dst}/sections/appendix.tex", "w").write(extract_tables("\n".join(L[app + 1 : end])).strip("\n") + "\n")
out += ["\\input{sections/appendix}", ""] + L[end:]
open(f"{dst}/main.tex", "w").write("\n".join(out))


def expand(t):
    while m := re.search(r"\\input\{([^}]+)\}", t):
        t = t[: m.start()] + open(f"{dst}/{m.group(1)}.tex").read().strip("\n") + t[m.end() :]
    return t


norm = lambda s: re.sub(r"\s+", "", s)
ok = norm(expand(open(f"{dst}/main.tex").read())) == norm(open(src).read())
print("verbatim-equivalent:", ok)
sys.exit(0 if ok else 1)
