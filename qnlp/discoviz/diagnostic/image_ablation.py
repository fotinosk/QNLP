"""
Does the image tower actually contribute to a hard-negative benchmark score?

Two checks on a trained ContrastiveVLM checkpoint:

1. **Ablation.** Re-score the benchmark with one modality corrupted, and
   compare against the real score.
     - Caption-pair benchmarks (ARO, SugarCREPE — one image, true/false
       caption): replace each row's image with some other row's image
       ("shuffled") and with an all-zero image ("zeros"). If accuracy holds
       up, the decision is being made entirely by the text tower and the
       benchmark never tested visual grounding. The `zeros` arm doubles as
       the **blind text-only baseline** for that benchmark.
     - Image-pair benchmarks (SVO-Probes — one caption, true/false image):
       the roles are swapped, so the corresponding ablation is on the caption
       — score each image pair against some other row's caption. Here accuracy
       SHOULD collapse to chance; if it doesn't, the model is reading
       something about the images that is independent of the caption.

2. **Image embedding spread.** Mean pairwise cosine between the embeddings of
   different images. Near 1.0 means the tower has collapsed to a constant
   vector — it emits the same embedding whatever it is shown.

The model is rebuilt the way the training run built it: the symbol inventory
is recollected from the same three datasets via `collect_symbol_sizes`, and
the towers come from `build_text_model`/`build_image_model`, mirroring
`qnlp/scripts/svo/reeval_checkpoint.py`. (The previous version constructed
`EinsumModel()` with no symbols and could not match any saved checkpoint, and
had no frozen-CLIP-text path at all.)

A checkpoint only loads under the same env-driven config that produced it
(`ML_*`/`SC_ML_*`/`SVO_ML_*`, `IMAGE_MODEL_*`, `TEXT_MODEL_*`), so pass the
same environment — or use --image-backbone/--text-backbone/--dataset-suffix,
which set those vars before the config singletons are read.

Usage:
    python -m qnlp.discoviz.diagnostic.image_ablation <checkpoint> --task aro
    python -m qnlp.discoviz.diagnostic.image_ablation <checkpoint> \
        --task sugarcrepe --image-backbone ttn --text-backbone clip \
        --json results/ablation/sugarcrepe_ttn_clip.json
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

# `kind` decides which modality gets corrupted:
#   caption_pair -> one image, true/false caption  -> corrupt the IMAGE
#   image_pair   -> one caption, true/false image  -> corrupt the CAPTION
#
# The dataset column layout is inlined here rather than imported from each
# task's `run.py`, deliberately: those modules `import mlflow` at top level,
# which on this cluster pulls pandas -> pyarrow and dies outright
# (`ImportError: numpy.core.multiarray failed to import` -- the env has numpy
# 2.2.6 against a pyarrow built for numpy 1.x). A read-only diagnostic should
# not depend on the training pipeline's experiment-tracking imports. Keep these
# in sync with the corresponding run.py if the datasets ever change shape.
TASKS = {
    "aro": {
        "kind": "caption_pair",
        "config": ("qnlp.scripts.aro_contrastive.config", "ExperimentConfig"),
        "parquets": ("aro_train{s}", "aro_val{s}", "aro_test{s}"),
        "symbol_cols": ["true_symbols", "false_symbols"],
        "image_columns": None,
        "image_column": "local_image_path",
        "env_prefix": "ML_",
    },
    "sugarcrepe": {
        "kind": "caption_pair",
        "config": ("qnlp.scripts.sugarcrepe_full.config", "SugarCrepeExperimentConfig"),
        "parquets": ("sugarcrepe_full_train{s}", "sugarcrepe_full_val{s}", "sugarcrepe_full_test{s}"),
        "symbol_cols": ["true_symbols", "false_symbols"],
        "image_columns": None,
        "image_column": "local_image_path",
        "env_prefix": "SC_ML_",
    },
    "svo": {
        "kind": "image_pair",
        "config": ("qnlp.scripts.svo.config", "SVOExperimentConfig"),
        "parquets": ("svo_train_probes{s}", "svo_val_probes{s}", "svo_test_probes{s}"),
        "symbol_cols": ["symbols"],
        "image_columns": ["true_local_image_path", "false_local_image_path"],
        "image_column": "true_local_image_path",
        "env_prefix": "SVO_ML_",
    },
}


def _compiled_columns(task: str) -> list[tuple]:
    """Mirrors each run.py's own `_compiled_columns()`. `caption_compiled_columns`
    returns the 4-tuple (diagram, symbols, key, path) for the DisCoCat text tower
    and the 2-tuple (text, key) raw-passthrough form for frozen CLIP text."""
    from qnlp.discoviz.models.clip_text_model import caption_compiled_columns

    if task == "svo":
        return [caption_compiled_columns("diagram", "symbols", "processed_text", "caption")]
    return [
        caption_compiled_columns("true_diagram", "true_symbols", "true_processed_text", "true_caption", "true_path"),
        caption_compiled_columns(
            "false_diagram", "false_symbols", "false_processed_text", "false_caption", "false_path"
        ),
    ]


def _symbols_of(entry):
    """A caption batch entry is a (diagram, symbols) tuple for the DisCoCat
    text tower and a plain string for the frozen CLIP text tower. Returns the
    symbol list where there is one, else None (nothing to OOV-filter on)."""
    if isinstance(entry, (tuple, list)) and len(entry) > 1:
        return entry[1]
    return None


def build_model_and_datasets(task: str, checkpoint_path: Path):
    """Rebuild the training run's model, then load the checkpoint into it.
    Imports are deferred so the backbone flags can set the env first."""
    from importlib import import_module

    from torchvision import transforms

    from qnlp.constants import constants
    from qnlp.discoviz.models.clip_text_model import build_text_model, text_model_hyperparams
    from qnlp.discoviz.models.image_model import build_image_model, image_model_hyperparams
    from qnlp.domain.datasets.dataloader import get_dataloaders
    from qnlp.domain.datasets.dataset import collect_symbol_sizes
    from qnlp.domain.models.vlm.contrastive_vlm import ContrastiveVLM
    from qnlp.utils.torch_utils import get_device

    spec = TASKS[task]
    cfg_module, cfg_name = spec["config"]
    cfg = getattr(import_module(cfg_module), cfg_name)()
    device = get_device()

    suffix = cfg.dataset_suffix
    parquets = [constants.datasets_path / f"{p.format(s=suffix)}.parquet" for p in spec["parquets"]]

    size = image_model_hyperparams.image_size
    val_transform = transforms.Compose(
        [
            transforms.Resize((size, size)),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
    _, datasets = get_dataloaders(
        train_parquet=parquets[0],
        val_parquet=parquets[1],
        test_parquet=parquets[2],
        batch_size=cfg.batch_size,
        train_transform=val_transform,
        val_transform=val_transform,
        image_columns=spec["image_columns"],
        compiled_columns=_compiled_columns(task),
        use_non_linear_contractions=cfg.use_non_linear_contractions,
    )
    symbols, sizes = collect_symbol_sizes(
        datasets,
        spec["symbol_cols"],
        remap={constants.embedding_dim: cfg.embedding_dim, constants.bond_dim: cfg.bond_dim},
    )

    text_kwargs = {"use_weight_norm": cfg.use_weight_norm} if hasattr(cfg, "use_weight_norm") else {}
    text_model = build_text_model(
        cfg.embedding_dim,
        symbols,
        sizes,
        non_linear_contractions=cfg.use_non_linear_contractions,
        **text_kwargs,
    )
    image_model = build_image_model(cfg.embedding_dim)
    model = ContrastiveVLM(
        text_model,
        image_model,
        embedding_dim=cfg.embedding_dim,
        use_mlp_head=getattr(cfg, "use_mlp_head", False),
        use_projection_head=cfg.use_alignment_head,
    )

    # Build on CPU, load, THEN move -- not the other way round.
    # `EinsumModel.load_state_dict` rebuilds `self.weights` as
    # `nn.ParameterList([nn.Parameter(torch.empty(size)) ...])`, which lands on
    # CPU. Loading into an already-moved model therefore leaves the text tower on
    # CPU while the heads and image tower sit on CUDA, and the first head call
    # dies with "Expected all tensors to be on the same device". The same latent
    # ordering exists in `qnlp/scripts/svo/reeval_checkpoint.py`, which has only
    # ever been run with the frozen-CLIP text tower (no such rebuild), so it has
    # not been hit there.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    meta = {
        "task": task,
        "checkpoint": str(checkpoint_path),
        "epoch": checkpoint.get("epoch"),
        "image_backbone": getattr(image_model_hyperparams, "image_backbone", "ttn"),
        "text_backbone": text_model_hyperparams.text_backbone,
        "dataset_suffix": suffix,
        "embedding_dim": cfg.embedding_dim,
        "bond_dim": cfg.bond_dim,
        "non_linear_contractions": cfg.use_non_linear_contractions,
        "n_symbols": len(symbols),
        "text_params": sum(p.numel() for p in text_model.parameters() if p.requires_grad),
        "image_params": sum(p.numel() for p in image_model.parameters() if p.requires_grad),
        "total_trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "test_parquet": str(parquets[2]),
        "test_rows": len(datasets[2]),
    }
    print(json.dumps(meta, indent=2), flush=True)
    return model, datasets[2], device, meta


def make_loader(dataset, n: int, batch_size: int) -> DataLoader:
    from qnlp.domain.datasets.dataloader import vlm_collate_fn

    n = min(n, len(dataset))
    idx = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(0))[:n].tolist()
    return DataLoader(Subset(dataset, idx), batch_size=batch_size, shuffle=False, collate_fn=vlm_collate_fn)


def _summarise(results: dict, cosines: dict) -> dict:
    out = {}
    print(f"\n{'variant':<18}{'N':>7}{'hard_neg_acc':>14}{'true_cos':>10}{'false_cos':>11}")
    for name, correct in results.items():
        n = len(correct)
        if not n:
            continue
        acc, tc, fc = sum(correct) / n, cosines[name][0] / n, cosines[name][1] / n
        out[name] = {"n": n, "hard_neg_acc": acc, "true_cos": tc, "false_cos": fc}
        print(f"{name:<18}{n:>7}{acc:>14.4f}{tc:>10.4f}{fc:>11.4f}")
    return out


def ablate_caption_pair(model, loader, device) -> dict:
    """ARO / SugarCREPE: fixed image, true/false caption — corrupt the IMAGE."""
    known = set(getattr(model.text_model, "sym2weight", {}).keys()) or None
    results = {k: [] for k in ("real", "shuffled", "zeros")}
    cosines = {k: [0.0, 0.0] for k in results}

    with torch.no_grad():
        for batch in loader:
            true_caps, false_caps = batch["true_caption"], batch["false_caption"]
            if known is None:
                valid = list(range(len(true_caps)))
            else:
                valid = [
                    i
                    for i in range(len(true_caps))
                    if all(s in known for s in (_symbols_of(true_caps[i]) or []))
                    and all(s in known for s in (_symbols_of(false_caps[i]) or []))
                ]
            if not valid:
                continue
            images = batch["local_image_path"][valid].to(device)
            tc = [true_caps[i] for i in valid]
            fc = [false_caps[i] for i in valid]

            variants = {
                "real": images,
                "shuffled": images[torch.roll(torch.arange(len(valid)), 1)],
                "zeros": torch.zeros_like(images),
            }
            for name, imgs in variants.items():
                out = model(imgs, tc, fc)
                pos = F.cosine_similarity(out["true_caption_embeddings"], out["image_embeddings"])
                neg = F.cosine_similarity(out["false_caption_embeddings"], out["image_embeddings"])
                ok = torch.isfinite(pos) & torch.isfinite(neg)
                results[name] += (pos[ok] > neg[ok]).tolist()
                cosines[name][0] += pos[ok].sum().item()
                cosines[name][1] += neg[ok].sum().item()

    return _summarise(results, cosines)


def ablate_image_pair(model, loader, device) -> dict:
    """SVO-Probes: fixed caption, true/false image — corrupt the CAPTION."""
    known = set(getattr(model.text_model, "sym2weight", {}).keys()) or None
    results = {k: [] for k in ("real", "shuffled_caption")}
    cosines = {k: [0.0, 0.0] for k in results}

    with torch.no_grad():
        for batch in loader:
            caps = batch["caption"]
            if known is None:
                valid = list(range(len(caps)))
            else:
                valid = [i for i in range(len(caps)) if all(s in known for s in (_symbols_of(caps[i]) or []))]
            if len(valid) < 2:
                continue
            true_images = batch["true_local_image_path"][valid].to(device)
            false_images = batch["false_local_image_path"][valid].to(device)
            real_caps = [caps[i] for i in valid]
            rolled_caps = real_caps[-1:] + real_caps[:-1]

            for name, cap_batch in (("real", real_caps), ("shuffled_caption", rolled_caps)):
                true_out = model(true_images, cap_batch)
                false_out = model(false_images, cap_batch)
                cap_emb = true_out["true_caption_embeddings"]
                pos = F.cosine_similarity(cap_emb, true_out["image_embeddings"])
                neg = F.cosine_similarity(cap_emb, false_out["image_embeddings"])
                ok = torch.isfinite(pos) & torch.isfinite(neg)
                results[name] += (pos[ok] > neg[ok]).tolist()
                cosines[name][0] += pos[ok].sum().item()
                cosines[name][1] += neg[ok].sum().item()

    return _summarise(results, cosines)


def image_spread(model, loader, image_column: str, device) -> dict:
    """Mean pairwise cosine between different images' embeddings — near 1.0 is
    a collapsed tower emitting one constant vector."""
    embeddings = []
    with torch.no_grad():
        for batch in loader:
            embeddings.append(model.image_head(model.image_model(batch[image_column].to(device))))
    emb = F.normalize(torch.cat(embeddings), dim=-1)
    sim = emb @ emb.t()
    off_diag = sim[~torch.eye(len(emb), dtype=torch.bool, device=emb.device)]
    stats = {
        "n_images": len(emb),
        "pairwise_cos_mean": off_diag.mean().item(),
        "pairwise_cos_min": off_diag.min().item(),
        "pairwise_cos_std": off_diag.std().item(),
        "per_dim_std": emb.std(0).mean().item(),
    }
    print(f"\nimage embeddings: n={stats['n_images']}")
    print(
        f"  pairwise cosine between DIFFERENT images: mean {stats['pairwise_cos_mean']:.4f}  "
        f"min {stats['pairwise_cos_min']:.4f}  std {stats['pairwise_cos_std']:.4f}"
    )
    print(f"  per-dimension std across images: {stats['per_dim_std']:.5f}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--task", choices=sorted(TASKS), default="aro")
    parser.add_argument("-n", type=int, default=512, help="rows to sample (the DisCoCat text tower is slow on CPU)")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--image-backbone", choices=["ttn", "clip", "dttn"], default=None)
    parser.add_argument("--text-backbone", choices=["discocat", "clip"], default=None)
    parser.add_argument("--dataset-suffix", default=None, help="sets the task's own *_DATASET_SUFFIX env var")
    parser.add_argument("--json", type=Path, default=None, help="write the full result dict here")
    args = parser.parse_args()

    # Must happen before the config/hyperparam singletons are imported.
    if args.image_backbone:
        os.environ["IMAGE_MODEL_IMAGE_BACKBONE"] = args.image_backbone
    if args.text_backbone:
        os.environ["TEXT_MODEL_TEXT_BACKBONE"] = args.text_backbone
    if args.dataset_suffix is not None:
        os.environ[f"{TASKS[args.task]['env_prefix']}DATASET_SUFFIX"] = args.dataset_suffix

    model, test_ds, device, meta = build_model_and_datasets(args.task, args.checkpoint)
    loader = make_loader(test_ds, args.n, args.batch_size)

    spec = TASKS[args.task]
    if spec["kind"] == "caption_pair":
        ablation = ablate_caption_pair(model, loader, device)
    else:
        ablation = ablate_image_pair(model, loader, device)
    spread = image_spread(model, loader, spec["image_column"], device)

    result = {**meta, "n_requested": args.n, "ablation": ablation, "image_spread": spread}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
