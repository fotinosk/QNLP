"""
docs/plans/paper_experiments_plan.md's Step 4: build image-partitioned train/val/test
SugarCREPE datasets for training (not just the existing unsplit eval-only
`sugarcrepe_full_eval`).

Split policy (revised 2026-09-25): **test stays fully image-disjoint from
train and val**, so the headline SugarCREPE number carries no leakage
caveat -- but **train and val may share images with each other**, since a
fully three-way image-disjoint split leaves only ~936 training images,
too few for a from-scratch TTN tower per this project's established SVO
finding. This roughly doubles the training-side image pool (~1,248 vs
~936) while leaving the one number that needs to be clean untouched.

Implemented as two sequential group splits rather than one three-way split:
  1. Split by image (`local_image_path`) into a test-only pool (20%) and a
     train+val pool (80%) -- guarantees zero image overlap between test and
     the other two.
  2. Split the train+val pool by `sample_id` (a plain row split, no image
     grouping) into train (75% of the pool = 60% of the total) and val (25%
     of the pool = 20% of the total) -- rows sharing a sample_id (the True/
     False halves of one contrastive pair) must stay together for
     ContrastivePairStrategy to reconstruct the pair, but different
     sample_ids are free to share an image.

Word-frequency threshold: same scale-correction logic as SVO's D2. The
reference's relative strictness is 0.56% (50/8,984 rows); on SugarCREPE's
7,511 rows that is ~42 -- default 42, override via
SUGARCREPE_PREP_WORD_FREQ_THRESHOLD.

Usage:
    python -m qnlp.scripts.sugarcrepe_full.create_train_dataset
"""

import os
import re
from collections import Counter

import polars as pl

from qnlp.constants import constants
from qnlp.core.data_engine.dataset_creator.dataset_generator import enrich_atoms, split_by_groups
from qnlp.core.data_engine.dataset_creator.strategies.contrastive_pair import ContrastivePairStrategy
from qnlp.utils.logging import setup_logger

logger = setup_logger(log_name="sugarcrepe_full_prepare_datasets")

ATLAS_NAME = "sugarcrepe_full"
ATLAS_DERIVED_DIR = constants.atlases_path / ATLAS_NAME / "derived_v1"

WORD_FREQ_THRESHOLD = int(os.environ.get("SUGARCREPE_PREP_WORD_FREQ_THRESHOLD", 42))
OUTPUT_PREFIX = os.environ.get("SUGARCREPE_PREP_OUTPUT_PREFIX", "sugarcrepe_full")
# Written AFTER the split name -- `{prefix}_{split}{suffix}.parquet` -- because
# that is the shape run.py reads (`sugarcrepe_full_{split}{SC_ML_DATASET_SUFFIX}
# .parquet`). The prefix env var alone cannot produce a trainable dataset: it
# puts the discriminator before the split name, where no SC_ML_DATASET_SUFFIX
# value can match it. Use this to build a second threshold's data alongside the
# first instead of over it.
OUTPUT_SUFFIX = os.environ.get("SUGARCREPE_PREP_OUTPUT_SUFFIX", "")
# Refuse to clobber existing parquets unless asked. Re-running a dataset builder
# in place is how SVO's `_thresh150_lemmafix` split stopped being reproducible
# (docs/plans/paper_experiments_plan.md, Step 5) -- the numbers already reported from a
# parquet cannot be re-derived once it has been overwritten.
ALLOW_OVERWRITE = os.environ.get("SUGARCREPE_PREP_OVERWRITE", "").lower() in {"1", "true", "yes"}
TEST_FRAC = 0.2
SPLIT_SEED = 42
_WORD_RE = re.compile(r"[a-z']+")


def _words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def _filter_by_word_frequency(atoms: pl.DataFrame, threshold: int) -> pl.DataFrame:
    counts: Counter[str] = Counter()
    for text in atoms["processed_text"].to_list():
        counts.update(_words(text))

    def _all_words_frequent(text: str) -> bool:
        return all(counts[w] >= threshold for w in _words(text))

    before = len(atoms)
    atoms = atoms.filter(pl.col("processed_text").map_elements(_all_words_frequent, return_dtype=pl.Boolean))
    logger.info(f"Word-frequency filter (<{threshold} occurrences): {before} -> {len(atoms)} rows")
    return atoms


def run() -> None:
    atoms = enrich_atoms([ATLAS_DERIVED_DIR], compute_contraction_paths=True)
    atoms = _filter_by_word_frequency(atoms, WORD_FREQ_THRESHOLD)

    # Stage 1: carve out a fully image-disjoint test pool.
    trainval_atoms, _, test_atoms = split_by_groups(
        atoms, ratios=(1.0 - TEST_FRAC, 0.0, TEST_FRAC), seed=SPLIT_SEED, group_column="local_image_path"
    )

    # Stage 2: row-split what's left (train/val may share images).
    train_atoms, val_atoms, _ = split_by_groups(
        trainval_atoms, ratios=(0.75, 0.25, 0.0), seed=SPLIT_SEED, group_column="sample_id"
    )

    def _images(split: pl.DataFrame) -> set[str]:
        return set(split["local_image_path"].to_list())

    train_imgs, val_imgs, test_imgs = _images(train_atoms), _images(val_atoms), _images(test_atoms)
    assert not (train_imgs & test_imgs), "train/test image overlap"
    assert not (val_imgs & test_imgs), "val/test image overlap"
    trainval_overlap = train_imgs & val_imgs
    logger.info(
        f"Image pools: train={len(train_imgs)}, val={len(val_imgs)}, test={len(test_imgs)} "
        f"(train/val overlap: {len(trainval_overlap)} images, "
        f"{100 * len(trainval_overlap) / max(len(train_imgs | val_imgs), 1):.1f}% of the train+val pool -- "
        f"expected by design, test stays disjoint from both)"
    )

    strategy = ContrastivePairStrategy()
    datasets_path = constants.datasets_path
    datasets_path.mkdir(parents=True, exist_ok=True)

    splits = [("train", train_atoms), ("val", val_atoms), ("test", test_atoms)]
    out_paths = {name: datasets_path / f"{OUTPUT_PREFIX}_{name}{OUTPUT_SUFFIX}.parquet" for name, _ in splits}
    existing = [p for p in out_paths.values() if p.exists()]
    if existing and not ALLOW_OVERWRITE:
        raise SystemExit(
            f"Refusing to overwrite {len(existing)} existing parquet(s): "
            f"{', '.join(p.name for p in existing)}.\n"
            "Set SUGARCREPE_PREP_OUTPUT_SUFFIX to build alongside them (and pass the same "
            "value as SC_ML_DATASET_SUFFIX when training), or SUGARCREPE_PREP_OVERWRITE=true "
            "to replace them deliberately."
        )

    for split_name, split_atoms in splits:
        composed = strategy.compose(split_atoms)
        out_path = out_paths[split_name]
        composed.write_parquet(out_path)
        logger.info(f"{out_path.name}: {len(composed)} contrastive pairs")


if __name__ == "__main__":
    run()
