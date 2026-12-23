"""
Grow the SVO *training* set from our own atlas while keeping the reference
DisCoCLIP paper's val/test splits byte-identical, so the resulting accuracy is
still directly comparable to their reported 83.55 / 93.68.

Why not just re-split our pool: our `row` split mode reuses positive images
across splits (~86% of test images also appear in train), which is what
produced the inflated 91.71 we had to withdraw. The reference's own split has
~39.6% such reuse. Any number from a freshly re-split pool is therefore not
comparable to theirs, and not defensible on its own.

What this does instead:
  * val / test / swap-eval are COPIED from the reference's own files, unchanged.
  * train = the reference's train rows PLUS extra rows from our atlas that have
    no contact with their val/test at all -- screened on positive image,
    negative image, caption, and (caption, positive image) pair.
  * The extras therefore add ZERO train/test overlap: the measured overlap of
    the augmented train set is exactly the reference's own 39.6%, which the
    audit block at the end re-measures and prints rather than assuming.

The word-frequency threshold is the second lever: it sets how much of the atlas
survives filtering at all (lower threshold -> more rows, larger vocabulary, and
fewer examples per word tensor). Sweep it via SVO_AUG_WORD_FREQ_THRESHOLD.

Usage:
    SVO_AUG_WORD_FREQ_THRESHOLD=50 SVO_AUG_OUTPUT_SUFFIX=_aug50 \
        python -m qnlp.scripts.svo.build_augmented_train
"""

import glob
import os
import shutil

import polars as pl

from qnlp.constants import constants
from qnlp.core.data_engine.dataset_creator.dataset_generator import enrich_atoms
from qnlp.scripts.svo.prepare_datasets import _build_probes_split, _filter_by_word_frequency
from qnlp.utils.logging import setup_logger

logger = setup_logger(log_name="svo_augmented_train")

REF_SUFFIX = os.environ.get("SVO_AUG_REF_SUFFIX", "_e1_refdata")
OUTPUT_SUFFIX = os.environ.get("SVO_AUG_OUTPUT_SUFFIX", "_aug50")
WORD_FREQ_THRESHOLD = int(os.environ.get("SVO_AUG_WORD_FREQ_THRESHOLD", 50))
# The reference protocol does not screen captions at all -- a caption may appear
# in both train and test paired with different images. Screening them makes us
# strictly stricter than them at a real cost in rows, so it is a knob, and both
# counts are logged either way.
SCREEN_CAPTIONS = os.environ.get("SVO_AUG_SCREEN_CAPTIONS", "true").lower() in {"1", "true", "yes"}
RECOVER_LOST = os.environ.get("SVO_AUG_RECOVER_LOST", "true").lower() in {"1", "true", "yes"}


def _norm(paths) -> list[str]:
    """Image identity across the two sources is the file's basename: the
    reference CSVs and our atlas store different directory prefixes for the
    same downloaded SVO-Probes images."""
    return [p.rsplit("/", 1)[-1] if p is not None else "" for p in paths]


def _recover_lost_atoms(atoms: pl.DataFrame) -> pl.DataFrame:
    """Re-attach atlas rows whose CCG diagrams the LMDB no longer holds.

    `enrich_atoms` currently drops 8,407 of 26,189 atoms as "CCG compilation
    failures", but 4,889 of those were compiled successfully in the past and
    their diagrams are still stored in the `svo_*_probes_thresh*.parquet` files
    built at the time. Recovering them from disk restores the pool to 22,671
    rows without re-running the (slow, memory-leaky) CCG compile.

    Only our own atlas-derived `thresh*` files are read. The `_aug*` / `_e1_*`
    files embed DisCoCLIP's 5,286 reference rows, which live in a separate
    sample_id namespace and were never atlas rows.
    """
    have = set(atoms["sample_id"].cast(pl.String).to_list())
    want = [
        "sample_id",
        "pos_local_image_path",
        "neg_local_image_path",
        "diagram",
        "symbols",
        "subj_neg",
        "verb_neg",
        "obj_neg",
        "subj",
        "verb",
        "obj",
    ]

    frames = []
    for f in sorted(glob.glob(str(constants.datasets_path / "svo_*_probes_thresh*.parquet"))):
        df = pl.read_parquet(f)
        if "diagram" not in df.columns:
            continue
        df = df.with_columns(pl.col("sample_id").cast(pl.String)).rename(
            {"true_local_image_path": "pos_local_image_path", "false_local_image_path": "neg_local_image_path"}
        )
        df = df.filter(~pl.col("sample_id").is_in(list(have)) & pl.col("diagram").is_not_null())
        if df.height:
            frames.append(df.select(want))
    if not frames:
        logger.info("no lost atoms recoverable from disk")
        return atoms

    lost = pl.concat(frames, how="vertical").unique(subset=["sample_id"], keep="first")

    # processed_text lives only in the train-shape parquets, not the probes ones.
    texts = []
    for f in sorted(glob.glob(str(constants.datasets_path / "svo_*_thresh*.parquet"))):
        df = pl.read_parquet(f)
        if "processed_text" not in df.columns or "local_image_path" not in df.columns:
            continue
        texts.append(df.with_columns(pl.col("sample_id").cast(pl.String)).select(["sample_id", "processed_text"]))
    if not texts:
        logger.warning("recovered rows carry no processed_text source -- skipping recovery")
        return atoms
    text_map = pl.concat(texts, how="vertical").unique(subset=["sample_id"], keep="first")

    before = lost.height
    lost = lost.join(text_map, on="sample_id", how="inner")
    logger.info(f"recovered {lost.height} lost atoms from disk ({before - lost.height} dropped for missing text)")

    merged = pl.concat([atoms.select(lost.columns), lost], how="vertical").unique(subset=["sample_id"], keep="first")
    logger.info(f"atlas pool restored: {atoms.height} -> {merged.height} rows")
    return merged


def run() -> None:
    d = constants.datasets_path
    ref_tr = pl.read_parquet(d / f"svo_train_probes{REF_SUFFIX}.parquet")
    ref_va = pl.read_parquet(d / f"svo_val_probes{REF_SUFFIX}.parquet")
    ref_te = pl.read_parquet(d / f"svo_test_probes{REF_SUFFIX}.parquet")
    logger.info(f"reference splits: train={ref_tr.height} val={ref_va.height} test={ref_te.height}")

    derived_dir = constants.atlases_path / "svo" / constants.derived_name
    atoms = enrich_atoms([derived_dir], lmdb_path=constants.lmdb_path, compute_contraction_paths=True)
    if RECOVER_LOST:
        atoms = _recover_lost_atoms(atoms)
    atoms = _filter_by_word_frequency(atoms, WORD_FREQ_THRESHOLD)
    logger.info(f"our atlas pool at threshold {WORD_FREQ_THRESHOLD}: {atoms.height} rows")

    # --- the screen -------------------------------------------------------
    eval_imgs = (
        set(_norm(ref_va["true_local_image_path"].to_list()))
        | set(_norm(ref_va["false_local_image_path"].to_list()))
        | set(_norm(ref_te["true_local_image_path"].to_list()))
        | set(_norm(ref_te["false_local_image_path"].to_list()))
    )
    eval_texts = set(ref_va["processed_text"].to_list()) | set(ref_te["processed_text"].to_list())
    ref_tr_pairs = set(zip(ref_tr["processed_text"].to_list(), _norm(ref_tr["true_local_image_path"].to_list())))
    logger.info(f"screen: {len(eval_imgs)} eval images, {len(eval_texts)} eval captions")

    # Guard against a silent no-op: if path normalisation did not line the two
    # sources up, the screen would remove nothing and leak the whole test set.
    pool_imgs = set(_norm(atoms["pos_local_image_path"].to_list()))
    shared = len(pool_imgs & eval_imgs)
    logger.info(f"pool/eval image-name intersection before screening: {shared}")
    assert shared > 100, (
        f"only {shared} shared image names -- the reference and atlas path formats do not line up, "
        "so the leakage screen is not actually screening anything"
    )

    pos = _norm(atoms["pos_local_image_path"].to_list())
    neg = _norm(atoms["neg_local_image_path"].to_list())
    txt = atoms["processed_text"].to_list()

    def _screen(screen_captions: bool) -> list[bool]:
        return [
            (p not in eval_imgs)
            and (n not in eval_imgs)
            and ((t, p) not in ref_tr_pairs)
            and (not screen_captions or t not in eval_texts)
            for p, n, t in zip(pos, neg, txt)
        ]

    strict, loose = _screen(True), _screen(False)
    logger.info(f"extras surviving: images+captions={sum(strict)}  images only={sum(loose)}  (of {atoms.height})")
    extras = atoms.filter(pl.Series(_screen(SCREEN_CAPTIONS)))
    logger.info(f"using screen_captions={SCREEN_CAPTIONS} -> {extras.height} extras")

    extras_probes = _build_probes_split(extras).select(ref_tr.columns)
    aug_tr = pl.concat([ref_tr, extras_probes], how="vertical")
    logger.info(f"augmented train: {ref_tr.height} reference + {extras_probes.height} extra = {aug_tr.height}")

    # --- write ------------------------------------------------------------
    aug_tr.write_parquet(d / f"svo_train_probes{OUTPUT_SUFFIX}.parquet")
    for split, df in [("val", ref_va), ("test", ref_te)]:
        shutil.copy(d / f"svo_{split}_probes{REF_SUFFIX}.parquet", d / f"svo_{split}_probes{OUTPUT_SUFFIX}.parquet")
    shutil.copy(d / f"svo_swap_eval{REF_SUFFIX}.parquet", d / f"svo_swap_eval{OUTPUT_SUFFIX}.parquet")

    # --- leakage audit, measured not assumed ------------------------------
    te_imgs = set(_norm(ref_te["true_local_image_path"].to_list()))
    te_pairs = set(zip(ref_te["processed_text"].to_list(), _norm(ref_te["true_local_image_path"].to_list())))
    for name, tr in [("reference train", ref_tr), ("augmented train", aug_tr)]:
        tr_imgs = set(_norm(tr["true_local_image_path"].to_list()))
        tr_pairs = set(zip(tr["processed_text"].to_list(), _norm(tr["true_local_image_path"].to_list())))
        logger.info(
            f"AUDIT {name}: rows={tr.height} "
            f"test-image overlap={100 * len(te_imgs & tr_imgs) / len(te_imgs):.1f}% "
            f"test-pair overlap={100 * len(te_pairs & tr_pairs) / len(te_pairs):.1f}%"
        )
    logger.info("the two AUDIT lines must agree: the extras add no new contact with test")


if __name__ == "__main__":
    run()
