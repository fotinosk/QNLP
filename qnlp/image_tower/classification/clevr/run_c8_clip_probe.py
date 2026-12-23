"""Task C8: can a trained probe on frozen CLIP recover CLEVR attributes from the
SAME downsampled images the TTN tower is trained on?

WHY THIS EXISTS
---------------
C7 measured CLIP's embedding GEOMETRY and was explicit about its own limitation:
cosine similarity shows what CLIP does at inference, not what a probe could dig
out of a low-variance direction. This asks the recoverability question directly,
and it does so at the TTN's own input resolution so the comparison is about the
representation rather than about pixels.

THE COMPARISON THIS IS, AND IS NOT
----------------------------------
IS: frozen CLIP features + a trained linear readout, versus the TTN tower's
    learned readout, on identical splits, seeds, heads, optimiser and scoring.
IS NOT: a parameter-matched comparison. CLIP ViT-B/32 brings ~87M pretrained
    vision parameters to a task where the TTN tower has ~10^3 trained from
    scratch. Only the readout is trained here, but the features are not free --
    they are the product of 400M image-text pairs. Report it as "frozen
    pretrained features vs a from-scratch tensor network", never as an
    equal-capacity result.

RESOLUTION IS THE POINT
-----------------------
`--img-size 16` feeds CLIP the same 16x16 crops the TTN sees, bicubically
upsampled to the 224x224 the encoder requires. Upsampling adds no information,
so CLIP is not handicapped relative to the TTN -- both see the same pixels.
The 32 and 64 arms are REFERENCE ROWS showing what CLIP recovers when given
more pixels than the TTN ever had; they answer "is CLIP weak here, or is the
resolution weak?" and must not be compared against TTN numbers.

WHY FEATURES ARE PRECOMPUTED
----------------------------
The encoder is frozen and in eval mode, so its output for a given image is
deterministic: precomputing once is numerically identical to re-encoding every
epoch, and 30x cheaper. This is the only reason the training loop is forked from
`cc.train_run_multihead`; the optimiser (AdamW, lr, weight_decay 1e-4), the
summed-cross-entropy multi-head loss, and the last-5-epoch scoring are copied
from it exactly, and every statistic still comes from `phase15_common`.

Run:
  conda run -n qnlp python -m qnlp.image_tower.classification.clevr.run_c8_clip_probe \
      --tasks objects relations --img-size 16 --seeds 0 1 2 3 4
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from qnlp.image_tower.classification.clevr import clevr_common as cc
from qnlp.image_tower.classification.quantum import phase15_common as pc
from qnlp.image_tower.classification.quantum.qttn_core import apply_head, build_head

MODEL_ID = "openai/clip-vit-base-patch32"
# CLIP's own preprocessing constants. Using anything else silently shifts the
# input distribution away from what the encoder was trained on.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_clip(device):
    from transformers import CLIPModel

    model = CLIPModel.from_pretrained(MODEL_ID).eval().to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    return model


@torch.no_grad()
def encode_split(clip, loader, device, batch_note=""):
    """[B,3,S,S] in [0,1] -> frozen CLIP image embeddings, labels kept aligned."""
    mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
    feats, labels = [], None
    for imgs, ys in loader:
        imgs = imgs.to(device)
        # Bicubic to CLIP's required 224. Adds no information to a 16x16 crop.
        imgs = nn.functional.interpolate(imgs, size=224, mode="bicubic", align_corners=False).clamp(0, 1)
        emb = clip.get_image_features(pixel_values=(imgs - mean) / std)
        feats.append(emb.float().cpu())
        labels = (
            {h: ([] if labels is None else labels[h]) + [v] for h, v in ys.items()}
            if labels
            else {h: [v] for h, v in ys.items()}
        )
    return torch.cat(feats), {h: torch.cat(v) for h, v in labels.items()}


def train_probe(train_xy, test_xy, heads, seed, lr, epochs, feat_dim):
    """Mirrors cc.train_run_multihead exactly, on cached features."""
    xtr, ytr = train_xy
    xte, yte = test_xy
    torch.manual_seed(seed)
    np.random.seed(seed)
    head = build_head(feat_dim, heads)
    optimizer = optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()
    bs = cc.CLEVR_PROTOCOL["batch_size"]

    curves = {h: [] for h in heads}
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(xtr.shape[0])
        for i in range(0, xtr.shape[0], bs):
            idx = perm[i : i + bs]
            optimizer.zero_grad()
            out = apply_head(head, xtr[idx])
            torch.stack([criterion(out[h], ytr[h][idx]) for h in heads]).sum().backward()
            optimizer.step()

        head.eval()
        with torch.no_grad():
            out = apply_head(head, xte)
            for h in heads:
                curves[h].append(100.0 * out[h].argmax(dim=1).eq(yte[h]).float().mean().item())
    return curves


def run_task(task, img_size, seeds, epochs, tune_epochs, lrs, clip, device):
    heads = cc.TASK_HEADS[task]
    floors = cc.majority_baselines(task=task, img_size=img_size, seed=seeds[0])
    print(f"\n=== C8 CLIP probe | task={task} | {img_size}x{img_size} | seeds={seeds} ===", flush=True)
    print("majority-class floors: " + ", ".join(f"{h}={v:.1f}%" for h, v in floors.items()), flush=True)

    cached = {}
    for s in seeds:
        tr, te = cc.get_loaders(task, img_size, cc.CLEVR_PROTOCOL, s)
        cached[s] = (encode_split(clip, tr, device), encode_split(clip, te, device))
    feat_dim = cached[seeds[0]][0][0].shape[1]
    print(f"frozen CLIP feature dim: {feat_dim}", flush=True)

    # Same courtesy the classical arms get in run_c3: a short lr search, then the
    # full run at the winner. Selected on the mean over heads at tune_epochs.
    best_lr, best_score = lrs[0], -1.0
    for lr in lrs:
        c = train_probe(*cached[seeds[0]], heads, seeds[0], lr, tune_epochs, feat_dim)
        m = float(np.mean([np.mean(c[h][-pc.SCORE_LAST_K :]) for h in heads]))
        print(f"  tune lr={lr}: mean over heads {m:.1f}%", flush=True)
        if m > best_score:
            best_lr, best_score = lr, m
    print(f"  chosen lr={best_lr}", flush=True)

    per_head = {h: [] for h in heads}
    for s in seeds:
        c = train_probe(*cached[s], heads, s, best_lr, epochs, feat_dim)
        for h in heads:
            per_head[h].append(c[h])
    out = {}
    for h in heads:
        arr = np.asarray(per_head[h])
        score = arr[:, -pc.SCORE_LAST_K :].mean(axis=1)
        out[h] = (float(score.mean()), float(score.std(ddof=1)) if len(seeds) > 1 else 0.0)
        print(
            f"  {h:<10} {out[h][0]:5.1f}% +/- {out[h][1]:4.1f}  "
            f"(floor {floors[h]:.1f}%, chance {cc.chance_rate(heads[h]):.1f}%)",
            flush=True,
        )
    return {"task": task, "img_size": img_size, "lr": best_lr, "floors": floors, "heads": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["objects", "relations"], choices=sorted(cc.TASK_HEADS))
    ap.add_argument("--img-size", type=int, nargs="+", default=[16])
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(5)))
    ap.add_argument("--epochs", type=int, default=cc.CLEVR_PROTOCOL["epochs"])
    ap.add_argument("--tune-epochs", type=int, default=10)
    ap.add_argument("--lrs", type=float, nargs="+", default=[0.03, 0.01, 0.003, 0.001])
    ap.add_argument("--out", default="c8_clip_probe")
    args = ap.parse_args()

    device = _device()
    print(f"device={device}  model={MODEL_ID}", flush=True)
    clip = load_clip(device)

    results = []
    for size in args.img_size:
        for task in args.tasks:
            results.append(run_task(task, size, args.seeds, args.epochs, args.tune_epochs, args.lrs, clip, device))
    pc.save({"arms": results, "seeds": args.seeds, "model": MODEL_ID}, f"{args.out}.json")


if __name__ == "__main__":
    main()
