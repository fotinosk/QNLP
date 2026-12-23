"""
docs/plans/paper_experiments_plan.md's Step 5: construct an SVO split whose measured
train/test overlap matches the reference DisCoCLIP paper's own split
(~39.6% of test positive images, ~39.4% of test (caption, image) pairs also
appear in train), rather than either of our two existing splits (`grouped`:
0% overlap, too strict; `row`: ~86% overlap, too leaky -- see
docs/plans/paper_experiments_plan.md's Step 5 "What the difference actually is").

Starts from the existing strict grouped, threshold-150 split
(svo_{train,val,test}_probes_thresh150_lemmafix.parquet -- zero image
overlap by construction) and deliberately re-injects a controlled fraction
of test's positive images into train: since the two are otherwise disjoint,
injecting a fraction f of test's distinct positive images into train
directly produces `f` measured image AND pair overlap (each positive image
in this filtered data has essentially one caption, so a duplicated image is
a duplicated (caption, image) pair too) -- no iterative tuning needed, just
set f = 0.396.

Val and test are untouched, so the existing svo_swap_eval_thresh150_lemmafix
.parquet (built from this same base test split) remains valid unchanged --
copy it under the new suffix rather than rebuilding it.

Usage:
    python -m qnlp.scripts.svo.build_overlap_matched_split
"""

import random
import shutil

import polars as pl

from qnlp.constants import constants
from qnlp.utils.logging import setup_logger

logger = setup_logger(log_name="svo_overlap_matched_split")

BASE_SUFFIX = "_thresh150_lemmafix"
OUT_SUFFIX = "_thresh150_overlapmatched"
TARGET_OVERLAP_FRAC = 0.396  # docs/plans/paper_experiments_plan.md Step 5: reference's measured 39.6%
SEED = 42


def run() -> None:
    datasets_path = constants.datasets_path

    train = pl.read_parquet(datasets_path / f"svo_train_probes{BASE_SUFFIX}.parquet")
    val = pl.read_parquet(datasets_path / f"svo_val_probes{BASE_SUFFIX}.parquet")
    test = pl.read_parquet(datasets_path / f"svo_test_probes{BASE_SUFFIX}.parquet")

    train_imgs_before = set(train["true_local_image_path"].to_list())
    test_imgs = sorted(set(test["true_local_image_path"].to_list()))
    assert not (train_imgs_before & set(test_imgs)), "base split is not actually image-disjoint"

    n_inject = round(TARGET_OVERLAP_FRAC * len(test_imgs))
    injected_imgs = set(random.Random(SEED).sample(test_imgs, n_inject))
    logger.info(f"Injecting {len(injected_imgs)}/{len(test_imgs)} test positive images into train.")

    injected_rows = test.filter(pl.col("true_local_image_path").is_in(injected_imgs))
    new_train = pl.concat([train, injected_rows], how="vertical_relaxed")

    # Measure achieved overlap the same way D1/Step 5 measured the reference's:
    # fraction of TEST positive images / (caption, image) pairs also in train.
    new_train_imgs = set(new_train["true_local_image_path"].to_list())
    img_overlap = len(new_train_imgs & set(test_imgs)) / len(test_imgs)

    def _pairs(df: pl.DataFrame) -> set[tuple]:
        # No processed_text column in this base split's probes parquet;
        # "diagram" is a deterministic function of the caption text, so it's
        # an equally valid pair-identity proxy for measuring overlap.
        return set(zip(df["true_local_image_path"].to_list(), df["diagram"].to_list()))

    test_pairs = _pairs(test)
    train_pairs = _pairs(new_train)
    pair_overlap = len(train_pairs & test_pairs) / len(test_pairs)

    logger.info(f"Achieved overlap: image={img_overlap:.3f} (target {TARGET_OVERLAP_FRAC}), pair={pair_overlap:.3f}")
    logger.info(f"Train rows: {len(train)} -> {len(new_train)} (+{len(injected_rows)} injected from test)")

    new_train.write_parquet(datasets_path / f"svo_train_probes{OUT_SUFFIX}.parquet")
    val.write_parquet(datasets_path / f"svo_val_probes{OUT_SUFFIX}.parquet")
    test.write_parquet(datasets_path / f"svo_test_probes{OUT_SUFFIX}.parquet")

    swap_src = datasets_path / f"svo_swap_eval{BASE_SUFFIX}.parquet"
    swap_dst = datasets_path / f"svo_swap_eval{OUT_SUFFIX}.parquet"
    shutil.copyfile(swap_src, swap_dst)
    logger.info(f"Copied {swap_src.name} -> {swap_dst.name} (test split unchanged, swap eval still valid).")


if __name__ == "__main__":
    run()
