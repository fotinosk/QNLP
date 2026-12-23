from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class SugarCrepeExperimentConfig(BaseSettings):
    """Mirrors qnlp/scripts/aro_contrastive/config.py's ExperimentConfig --
    same hyperparameters as the ARO runs (docs/plans/paper_experiments_plan.md's Step 4:
    "use the same hyperparameters as the ARO runs so the SugarCREPE and ARO
    columns are comparable"), own env prefix so a SugarCREPE job never picks
    up an ARO job's env overrides by accident."""

    embedding_dim: int = 512
    bond_dim: int = 10
    use_non_linear_contractions: bool = True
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

    use_alignment_head: bool = True

    model_config = SettingsConfigDict(env_prefix="SC_ML_")
