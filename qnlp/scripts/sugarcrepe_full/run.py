"""
docs/plans/paper_experiments_plan.md's Step 4: train M1/M2/M3 directly on SugarCREPE
(image-partitioned train/val/test from create_train_dataset.py), instead of
transferring an ARO checkpoint to it. Removes ARO's text-only shortcut by
construction -- SugarCREPE's negatives are built specifically to defeat it.

Same data shape as ARO (one image, true caption, false caption) and same
hyperparameters, so AROContrastiveStep/ContrastiveLoss apply unchanged --
only the dataset paths, config env prefix, and final eval differ. Reports
only evaluate_sugarcrepe's own held-out test accuracy as the headline
metric; no Winoground/ARO cross-eval here (out of scope for this run).
"""

import os
from datetime import datetime

import mlflow
import torch
from torchvision import transforms

from qnlp.constants import constants
from qnlp.core.training.losses.contrastive import ContrastiveLoss
from qnlp.core.training.trainer import Trainer
from qnlp.discoviz.models.clip_text_model import build_text_model, caption_compiled_columns, text_model_hyperparams
from qnlp.discoviz.models.image_model import build_image_model, image_model_hyperparams
from qnlp.domain.datasets.dataloader import get_dataloaders
from qnlp.domain.datasets.dataset import collect_symbol_sizes
from qnlp.domain.models.vlm.contrastive_vlm import ContrastiveVLM
from qnlp.scripts.aro_contrastive.step import AROContrastiveStep
from qnlp.scripts.coco_multi_caption.evaluate import evaluate_sugarcrepe
from qnlp.scripts.sugarcrepe_full.config import SugarCrepeExperimentConfig
from qnlp.utils.logging import setup_logger
from qnlp.utils.mlflow_utils import setup_mlflow_run
from qnlp.utils.seeding import set_seed
from qnlp.utils.torch_utils import get_device
from qnlp.utils.training_notifications import send_training_finished_notification

EXPERIMENT_NAME = "sugarcrepe_full"
logger = setup_logger(log_name=EXPERIMENT_NAME)

DATASETS_PATH = constants.datasets_path
SYMBOL_COLS = ["true_symbols", "false_symbols"]


def _compiled_columns() -> list[tuple]:
    return [
        caption_compiled_columns("true_diagram", "true_symbols", "true_processed_text", "true_caption", "true_path"),
        caption_compiled_columns(
            "false_diagram", "false_symbols", "false_processed_text", "false_caption", "false_path"
        ),
    ]


def run():
    cfg = SugarCrepeExperimentConfig()
    set_seed()
    device = get_device()

    suffix = cfg.dataset_suffix
    train_parquet = DATASETS_PATH / f"sugarcrepe_full_train{suffix}.parquet"
    val_parquet = DATASETS_PATH / f"sugarcrepe_full_val{suffix}.parquet"
    test_parquet = DATASETS_PATH / f"sugarcrepe_full_test{suffix}.parquet"
    logger.info(f"Datasets (suffix='{suffix}'): {train_parquet.name}, {val_parquet.name}, {test_parquet.name}")

    ts = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_tag = f"{ts}{suffix or '_default'}_pid{os.getpid()}"
    checkpoint_path = constants.checkpoints_path / EXPERIMENT_NAME / run_tag / "best_model.pt"
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("=" * 70)
    logger.info(f"MODEL CHECKPOINT PATH: {checkpoint_path}")
    logger.info("=" * 70)

    size = image_model_hyperparams.image_size
    train_transform = transforms.Compose(
        [
            transforms.RandomCrop(size, padding=4, padding_mode="reflect"),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    nlc = cfg.use_non_linear_contractions

    loaders, datasets = get_dataloaders(
        train_parquet=train_parquet,
        val_parquet=val_parquet,
        test_parquet=test_parquet,
        batch_size=cfg.batch_size,
        train_transform=train_transform,
        val_transform=val_transform,
        compiled_columns=_compiled_columns(),
        use_non_linear_contractions=nlc,
    )
    train_loader, val_loader, test_loader = loaders
    train_ds, val_ds, test_ds = datasets

    logger.info(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    symbols, sizes = collect_symbol_sizes(
        [train_ds, val_ds, test_ds],
        SYMBOL_COLS,
        remap={constants.embedding_dim: cfg.embedding_dim, constants.bond_dim: cfg.bond_dim},
    )
    logger.info(f"Collected {len(symbols)} unique symbols.")
    logger.info(f"Text backbone: {text_model_hyperparams.text_backbone}")

    text_model = build_text_model(
        cfg.embedding_dim, symbols, sizes, non_linear_contractions=nlc, use_weight_norm=True
    ).to(device)
    image_model = build_image_model(cfg.embedding_dim).to(device)
    model = ContrastiveVLM(
        text_model, image_model, embedding_dim=cfg.embedding_dim, use_projection_head=cfg.use_alignment_head
    ).to(device)

    loss_fn = ContrastiveLoss(
        temperature=cfg.temperature,
        triplet_weight=cfg.triplet_weight,
        triplet_margin=cfg.triplet_margin,
        distance=cfg.distance,
    ).to(device)

    step = AROContrastiveStep(loss_fn=loss_fn, device=device)

    param_groups = [
        {"params": text_model.parameters(), "lr": cfg.text_lr, "weight_decay": cfg.text_weight_decay},
        {"params": image_model.parameters(), "lr": cfg.image_lr, "weight_decay": cfg.image_weight_decay},
    ]
    head_params = list(model.image_head.parameters()) + list(model.text_head.parameters())
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.head_lr, "weight_decay": cfg.head_weight_decay})
    optimizer = torch.optim.AdamW(param_groups)

    params = {
        **cfg.model_dump(),
        **image_model_hyperparams.model_dump(),
        "text_model_params": sum(p.numel() for p in text_model.parameters()),
        "image_model_params": sum(p.numel() for p in image_model.parameters()),
    }

    with setup_mlflow_run(EXPERIMENT_NAME, params, 8080) as run:
        trainer = Trainer(
            model=model,
            optimizer=optimizer,
            step=step,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            monitor_metric="hard_neg_acc",
            checkpoint_path=checkpoint_path,
            max_epochs=cfg.max_epochs,
            patience=cfg.patience,
            min_delta=cfg.min_delta,
            max_grad_norm=cfg.max_grad_norm,
            device=device,
        )

        test_metrics = trainer.fit()

        def _guard(name: str, fn):
            try:
                return fn()
            except Exception as e:
                logger.warning(f"{name}: eval skipped ({type(e).__name__}: {e})")
                return None

        logger.info("--- SugarCREPE (held-out test split) ---")
        sc = _guard("SugarCREPE", lambda: evaluate_sugarcrepe(model, device, cfg.batch_size, parquet=test_parquet))

        sep = "=" * 60
        logger.info(sep)
        logger.info("FINAL RESULTS")
        logger.info(sep)
        logger.info("SugarCREPE (held-out test)")
        if sc:
            logger.info(f"  acc: {sc['hard_neg_acc']:.4f}  evaluated: {sc['n_evaluated']}  skipped: {sc['n_skipped']}")
        else:
            logger.info("  (unavailable)")
        logger.info(sep)

        if mlflow.active_run():
            if sc:
                mlflow.log_metrics({"sugarcrepe/test": sc["hard_neg_acc"]})
            mlflow.log_artifact(checkpoint_path)

        send_training_finished_notification(
            {
                "experiment": EXPERIMENT_NAME,
                "run": run.info.run_name,
                **test_metrics,
                "sugarcrepe_test": sc["hard_neg_acc"] if sc else float("nan"),
            }
        )


if __name__ == "__main__":
    run()
