"""Expand SVO training pairs by mining ADDITIONAL hard negative images.

THE PROBLEM THIS TARGETS
------------------------
Each SVO-Probes training row carries exactly ONE negative image, so the triplet
term sees a single fixed negative per caption and can fit that image rather than
the relation. That is the most likely reason every nonzero triplet weight hurt
(40000 -> 72.24, 100 -> 72.46, 0 -> 73.94 overall): the term was discarded
because it was badly conditioned, not because image-side hard negatives are
useless. SVO-Probes is scored exactly on image-side hard negatives, so throwing
that signal away should cost something.

WHY THIS IS NOT THE DATA-SCALE LEVER THAT ALREADY FAILED
--------------------------------------------------------
Growing the training set by loosening the word-frequency filter added rows but
added rare words faster, dropping rows-per-symbol 31.7 -> 5.2 and inflating the
text tower 1.66M -> 34.7M parameters; the result was flat. This adds rows with
**zero vocabulary growth**: same captions, same positive images, so n_symbols
stays 167 and text_model_params stays 1,656,832. Only the negative image varies.

HOW NEGATIVES ARE MINED
-----------------------
For a row with caption roles (subj, verb, obj), any OTHER training row whose
roles differ in exactly one position is a role-level hard negative, and its
positive image is an image that depicts the minimally-different relation. That
is the same construction principle SVO-Probes itself uses, applied within the
training split only.

Random negatives are deliberately not used: in-batch InfoNCE already supplies
those, and they are easy.

LEAKAGE
-------
Mined negatives are drawn only from the training split, and every candidate is
screened against the val/test positive AND negative images anyway, so no
evaluation image can enter training through this path. The positive images and
captions are untouched, so the split's own overlap figure is unchanged by
construction -- the audit re-measures it rather than asserting it.

Usage:
    SVO_NEG_K=3 SVO_NEG_OUTPUT_SUFFIX=_neg3 \
        python -m qnlp.scripts.svo.build_negative_resampled
"""

import os
import random
import shutil
from collections import defaultdict

import polars as pl

from qnlp.constants import constants
from qnlp.utils.logging import setup_logger

logger = setup_logger(log_name="svo_negative_resampled")

REF_SUFFIX = os.environ.get("SVO_NEG_REF_SUFFIX", "_e1_refdata")
OUTPUT_SUFFIX = os.environ.get("SVO_NEG_OUTPUT_SUFFIX", "_neg3")
K = int(os.environ.get("SVO_NEG_K", 3))  # extra negatives mined per original row
SEED = int(os.environ.get("SVO_NEG_SEED", 42))


def _base(p) -> str:
    return p.rsplit("/", 1)[-1] if p else ""


def run() -> None:
    d = constants.datasets_path
    tr = pl.read_parquet(d / f"svo_train_probes{REF_SUFFIX}.parquet")
    va = pl.read_parquet(d / f"svo_val_probes{REF_SUFFIX}.parquet")
    te = pl.read_parquet(d / f"svo_test_probes{REF_SUFFIX}.parquet")
    logger.info(f"reference train={tr.height} val={va.height} test={te.height}")

    # Never allow an evaluation image in as a negative, even though we only mine
    # from train (their split reuses images across splits).
    forbidden = set()
    for df in (va, te):
        forbidden |= {_base(p) for p in df["true_local_image_path"].to_list()}
        forbidden |= {_base(p) for p in df["false_local_image_path"].to_list()}
    logger.info(f"screen: {len(forbidden)} evaluation images excluded as negatives")

    rows = tr.to_dicts()
    # Index training positive images by their role triple.
    by_roles: dict[tuple, list[str]] = defaultdict(list)
    for r in rows:
        key = (str(r["subj"]).lower(), str(r["verb"]).lower(), str(r["obj"]).lower())
        by_roles[key].append(r["true_local_image_path"])

    # For each role triple, the triples differing in exactly ONE position.
    keys = list(by_roles)
    one_off: dict[tuple, list[str]] = {}
    for k in keys:
        pool: list[str] = []
        for other in keys:
            if other == k:
                continue
            if sum(a != b for a, b in zip(k, other)) == 1:
                pool.extend(by_roles[other])
        one_off[k] = [p for p in pool if _base(p) not in forbidden]

    cov = sum(1 for k in keys if one_off[k])
    logger.info(f"role triples: {len(keys)}; with >=1 mined negative: {cov} ({100 * cov / len(keys):.1f}%)")

    rng = random.Random(SEED)
    extra = []
    n_rows_with = 0
    for r in rows:
        key = (str(r["subj"]).lower(), str(r["verb"]).lower(), str(r["obj"]).lower())
        pool = [p for p in one_off[key] if _base(p) != _base(r["true_local_image_path"])]
        if not pool:
            continue
        n_rows_with += 1
        for neg in rng.sample(pool, min(K, len(pool))):
            if _base(neg) == _base(r["false_local_image_path"]):
                continue  # already the row's own negative
            new = dict(r)
            new["false_local_image_path"] = neg
            extra.append(new)

    logger.info(f"rows with a mined negative: {n_rows_with}/{len(rows)} ({100 * n_rows_with / len(rows):.1f}%)")
    logger.info(f"extra rows generated: {len(extra)}")
    if not extra:
        raise RuntimeError("no negatives mined -- nothing to write")

    out = pl.concat([tr, pl.DataFrame(extra, schema=tr.schema)], how="vertical")
    out.write_parquet(d / f"svo_train_probes{OUTPUT_SUFFIX}.parquet")
    for split in ("val", "test"):
        shutil.copy(d / f"svo_{split}_probes{REF_SUFFIX}.parquet", d / f"svo_{split}_probes{OUTPUT_SUFFIX}.parquet")
    shutil.copy(d / f"svo_swap_eval{REF_SUFFIX}.parquet", d / f"svo_swap_eval{OUTPUT_SUFFIX}.parquet")

    # --- audit: vocabulary and overlap must both be unchanged ---------------
    te_imgs = {_base(p) for p in te["true_local_image_path"].to_list()}
    for name, df in (("reference train", tr), ("resampled train", out)):
        imgs = {_base(p) for p in df["true_local_image_path"].to_list()}
        caps = set(df["processed_text"].to_list())
        logger.info(
            f"AUDIT {name}: rows={df.height} distinct_pos_images={len(imgs)} distinct_captions={len(caps)} "
            f"test-image overlap={100 * len(te_imgs & imgs) / len(te_imgs):.1f}%"
        )
    neg_imgs = {_base(p) for p in out["false_local_image_path"].to_list()}
    logger.info(
        f"AUDIT negatives: {len(neg_imgs)} distinct; leaked eval images among them: {len(neg_imgs & forbidden)}"
    )
    logger.info("positive images, captions and overlap must all be IDENTICAL between the two AUDIT lines")


if __name__ == "__main__":
    run()
