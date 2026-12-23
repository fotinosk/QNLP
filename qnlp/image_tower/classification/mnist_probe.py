"""
MNIST classification with the paper's own image towers.

Why this exists: the VLM results say what the image tower does inside a
contrastive objective, but a vision paper needs the tower measured on the
standard recognition benchmark on its own terms, against the same frozen-CLIP
tower the VLM baseline uses.

What makes this comparable to the VLM numbers rather than a separate experiment:
the towers come from `build_image_model`, so they are *literally* the towers the
ARO/SVO/SugarCREPE runs used, selected by the same `IMAGE_MODEL_*` env vars. Both
arms also receive byte-identical input — MNIST resized to the VLM's 64x64,
replicated to 3 channels and ImageNet-normalised, which is what
`CLIPImageModel` expects and inverts internally. Only a linear classifier is
added on top.

Deliberately no mlflow/wandb import: on this cluster `import mlflow` pulls
pandas -> pyarrow and dies (numpy 2.2.6 against a pyarrow built for numpy 1.x).

Arms (selected by env, one job each):
  * TTN, paper config      IMAGE_MODEL_USE_B1_FEATURE_MAP=true IMAGE_MODEL_CP_RANK=128
  * TTN, plain             (defaults: no B1 map, cp_rank 32)
  * frozen CLIP            IMAGE_MODEL_IMAGE_BACKBONE=clip   (only the head trains)

Usage:
    python -m qnlp.image_tower.classification.mnist_probe --epochs 15 \
        --json results/mnist/ttn_paper.json --tag ttn_paper
"""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from torch.utils.data import DataLoader
from torchvision import transforms

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def loaders(batch_size: int, img_size: int, root: str):
    """MNIST at the VLM's own resolution and normalisation, 1->3 channels so
    both towers see exactly the same tensors."""
    tf = transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Lambda(lambda x: x.repeat(3, 1, 1)),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    train = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=tf)
    test = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=tf)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=4, drop_last=True),
        DataLoader(test, batch_size=batch_size, shuffle=False, num_workers=4),
    )


def embedding_spread(model, loader, device, max_samples: int = 1024) -> dict:
    """Mean pairwise cosine between different images' tower embeddings — the same
    collapse metric the VLM ablation reports (`image_pairwise_cos_mean`). Near 1.0
    means the tower emits one constant vector whatever it is shown, which is a
    failure mode this project has hit repeatedly. Reported alongside accuracy so a
    weak arm can be diagnosed as "collapsed" rather than just "weak"."""
    import torch.nn.functional as F

    embs = []
    seen = 0
    model.eval()
    with torch.no_grad():
        for imgs, _ in loader:
            embs.append(model.tower(imgs.to(device)).float().cpu())
            seen += imgs.shape[0]
            if seen >= max_samples:
                break
    emb = F.normalize(torch.cat(embs)[:max_samples], dim=-1)
    sim = emb @ emb.t()
    off = sim[~torch.eye(len(emb), dtype=torch.bool)]
    return {
        "n_images": len(emb),
        "pairwise_cos_mean": off.mean().item(),
        "pairwise_cos_min": off.min().item(),
        "pairwise_cos_std": off.std().item(),
        "per_dim_std": emb.std(0).mean().item(),
    }


class TowerClassifier(nn.Module):
    def __init__(self, embedding_dim: int, n_classes: int = 10):
        super().__init__()
        from qnlp.discoviz.models.image_model import build_image_model

        self.tower = build_image_model(embedding_dim)
        self.head = nn.Linear(embedding_dim, n_classes)

    def forward(self, x):
        return self.head(self.tower(x))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--embedding-dim", type=int, default=512)
    ap.add_argument("--data-root", default="./data")
    ap.add_argument("--tag", default="mnist")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    from qnlp.discoviz.models.image_model import image_model_hyperparams
    from qnlp.utils.torch_utils import get_device

    device = get_device()
    img_size = image_model_hyperparams.image_size
    train_loader, test_loader = loaders(args.batch_size, img_size, args.data_root)

    model = TowerClassifier(args.embedding_dim).to(device)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    tower_trainable = sum(p.numel() for p in model.tower.parameters() if p.requires_grad)
    meta = {
        "tag": args.tag,
        "image_backbone": image_model_hyperparams.image_backbone,
        "use_b1_feature_map": image_model_hyperparams.use_b1_feature_map,
        "cp_rank": image_model_hyperparams.cp_rank,
        "image_bond_dim": image_model_hyperparams.bond_dim,
        "patch_size": image_model_hyperparams.patch_size,
        "img_size": img_size,
        "embedding_dim": args.embedding_dim,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "tower_trainable_params": tower_trainable,
        "total_trainable_params": trainable,
    }
    print(json.dumps(meta, indent=2), flush=True)

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay
    )
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, steps_per_epoch=len(train_loader), epochs=args.epochs
    )
    criterion = nn.CrossEntropyLoss()

    history = []
    best = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, seen, correct, loss_sum = time.time(), 0, 0, 0.0
        for imgs, labels in train_loader:
            imgs, labels = imgs.to(device), labels.to(device)
            opt.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            loss_sum += loss.item() * labels.numel()
            correct += (logits.argmax(1) == labels).sum().item()
            seen += labels.numel()
        train_acc = correct / seen

        model.eval()
        t_correct, t_seen = 0, 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs, labels = imgs.to(device), labels.to(device)
                t_correct += (model(imgs).argmax(1) == labels).sum().item()
                t_seen += labels.numel()
        test_acc = t_correct / t_seen
        best = max(best, test_acc)
        history.append({"epoch": epoch, "train_loss": loss_sum / seen, "train_acc": train_acc, "test_acc": test_acc})
        print(
            f"epoch {epoch:3d}  train_loss {loss_sum / seen:.4f}  train_acc {train_acc:.4f}  "
            f"test_acc {test_acc:.4f}  ({time.time() - t0:.0f}s)",
            flush=True,
        )

    spread = embedding_spread(model, test_loader, device)
    result = {
        **meta,
        "final_test_acc": history[-1]["test_acc"],
        "best_test_acc": best,
        "chance": 0.1,
        "embedding_spread": spread,
        "history": history,
    }
    print(
        f"\nembedding spread (collapse check): pairwise cos mean {spread['pairwise_cos_mean']:.4f} "
        f"(min {spread['pairwise_cos_min']:.4f}, per-dim std {spread['per_dim_std']:.5f}) over "
        f"{spread['n_images']} test images",
        flush=True,
    )
    print(
        f"\nFINAL {args.tag}: test_acc {history[-1]['test_acc']:.4f} (best {best:.4f}), "
        f"{trainable} trainable params, chance 0.1",
        flush=True,
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2))
        print(f"wrote {args.json}", flush=True)


if __name__ == "__main__":
    main()
