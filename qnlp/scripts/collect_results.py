"""
Scrape final metrics out of SGE job logs into one CSV, keyed by job id.

Why this exists: paper tables were being assembled by grepping logs by hand,
which is how a 512-row ablation sample ended up being quoted as a full-test
number. Every row here carries its job id, so any cell in the paper can be
traced back to the run that produced it.

Usage:
    python -m qnlp.scripts.collect_results --glob 'job_outputs/wA*' \
        --out results/coling/wave_a.csv
"""

import argparse
import csv
import glob
import os
import re

# Report lines carry a logging prefix, e.g.
#   "INFO | 2026-10-07 .. | run.py:218 |   attribution      4438   0.7943 .."
# so the metric name is NOT at line start -- anchoring there silently matched
# nothing and left every attribution/relation cell empty.
SVO_ROW = re.compile(r"(?:^|\|)\s*(overall|obj_neg|subj_neg|verb_neg)\s+(\d+)\s+([0-9.]+)", re.M)
ARO_ROW = re.compile(r"(?:^|\|)\s*(overall|attribution|relation)\s+(\d+)\s+([0-9.]+)", re.M)
# "SVO-Swap (hard-neg caption acc)" then "  acc      : 0.9263  evaluated=95".
# The old pattern grabbed the first float after the header, which was whatever
# number happened to follow (often the learning rate) -- hence swap "means" of
# 2.14 and 0.0030.
SWAP = re.compile(r"SVO-Swap[^\n]*\n.*?\bacc\s*:\s*([0-9.]+)", re.S)
TEST_METRICS = re.compile(r"Test metrics: (\{[^}]*\})")
HARD_NEG = re.compile(r"'hard_neg_acc': ([0-9.]+)")
IMG_COS = re.compile(r"'image_pairwise_cos_mean': ([0-9.]+)")
BEST_EPOCH = re.compile(r"Best epoch: (\d+)")
SEED = re.compile(r"_s(\d+)$")


def parse(path: str) -> dict | None:
    name = os.path.basename(path)
    if ".o" not in name:
        return None
    job_name, job_id = name.rsplit(".o", 1)
    try:
        text = open(path, errors="ignore").read()
    except OSError:
        return None

    if "Job finished successfully" not in text and "Job FAILED" not in text:
        status = "running"
    elif "Job FAILED" in text:
        status = "FAILED"
    else:
        status = "ok"

    row = {
        "job_name": job_name,
        "job_id": job_id,
        "status": status,
        "seed": (SEED.search(job_name).group(1) if SEED.search(job_name) else ""),
    }

    # The benchmark is identified by which report block the log contains, not by
    # the job name -- a renamed job still parses correctly.
    is_aro = "attribution" in text
    rows = ARO_ROW.findall(text) if is_aro else SVO_ROW.findall(text)
    row["benchmark"] = "aro" if is_aro else "svo"
    for metric, n, value in rows:
        row[metric] = value
        row[f"n_{metric}"] = n

    swap = SWAP.search(text)
    if swap and not is_aro:
        row["svo_swap"] = swap.group(1)

    tm = TEST_METRICS.findall(text)
    if tm:
        last = tm[-1]
        hn, ic = HARD_NEG.search(last), IMG_COS.search(last)
        if hn:
            row["test_hard_neg_acc"] = hn.group(1)
        if ic:
            row["image_pairwise_cos"] = ic.group(1)
    be = BEST_EPOCH.findall(text)
    if be:
        row["best_epoch"] = be[-1]
    return row


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True, help="e.g. 'job_outputs/wA*'")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [r for r in (parse(p) for p in sorted(glob.glob(args.glob))) if r]
    if not rows:
        print("no logs matched")
        return
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    done = sum(r["status"] == "ok" for r in rows)
    failed = sum(r["status"] == "FAILED" for r in rows)
    print(f"{len(rows)} logs -> {args.out}  (ok {done}, failed {failed}, running {len(rows) - done - failed})")
    for r in rows:
        if r["status"] != "running":
            key = "overall" if "overall" in r else "test_hard_neg_acc"
            print(f"  {r['job_name']:24s} {r['status']:6s} {r['benchmark']:4s} {key}={r.get(key, '-')}")


if __name__ == "__main__":
    main()
