from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class ExperimentConfig(BaseSettings):
    embedding_dim: int = 512
    bond_dim: int = 10

    # Toggle the non-linear pairwise contraction text model. Requires the dataset
    # to have been created with compute_contraction_paths=True.
    use_non_linear_contractions: bool = True

    # Selects which aro_{split}{suffix}.parquet files to train on. Empty = the
    # optimal-path datasets; "_rtl" / "_random" select the path-ablation variants.
    dataset_suffix: str = ""

    batch_size: int = 128
    text_lr: float = 0.001
    text_weight_decay: float = 0.001
    image_lr: float = 0.00005
    image_weight_decay: float = 0.05
    head_lr: float = 0.001
    head_weight_decay: float = 0.001

    max_epochs: int = 100
    patience: int = 10
    min_delta: float = 0.0001
    max_grad_norm: float = 1.0

    temperature: float = 0.07
    triplet_weight: float = 40000.0
    triplet_margin: float = 0.2
    distance: Literal["cosine", "euclidean"] = "cosine"

    # Control for "does the image tower contribute to the ARO score at all?"
    # (docs/logs/acl_results_log.md). True freezes the image tower at its random
    # initialisation, so the only thing that can learn on the image side is the
    # projection head. If ARO accuracy is unchanged against a trained tower, the
    # tower contributes nothing even through training dynamics -- which is the
    # one reading the all-zero-image ablation cannot rule out on its own.
    freeze_image_tower: bool = False

    # Default True preserves existing behavior for this pipeline's ongoing
    # work (dataset-suffix path ablations etc). The TRUE legacy script that
    # produced the documented 78% hard_neg_accuracy
    # (qnlp/discoviz/trainers/unfrozen/train_aro_clean.py) has no learnable
    # head at all - set to False via -v ML_USE_ALIGNMENT_HEAD=false for a
    # faithful legacy-matching run. See qnlp/scripts/svo/config.py for the
    # full archaeology behind this.
    use_alignment_head: bool = True

    model_config = SettingsConfigDict(env_prefix="ML_")
