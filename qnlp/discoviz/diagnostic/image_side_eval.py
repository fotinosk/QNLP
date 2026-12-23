"""
Quantify what the image tower contributes on a caption-pair benchmark (ARO,
SugarCREPE), by scoring the benchmark's own data in the one direction that
*cannot* be answered without the image.

The problem with ARO as published: both candidate captions are scored against
the **same** image, so the image never has to break a tie, and
`image_ablation.py` shows every model here scores the same with a blank image.
No amount of re-scoring ARO in that direction can show an image contribution.

This flips the direction instead. Keep each row's **true caption** fixed and ask
whether it prefers its **own** image over another row's image. That is the
SVO-Probes decision shape applied to ARO's images, so it isolates the image
tower on the same data the ARO number is reported on, with no retraining.

Three measurements, all on the same sampled subset of the test split:

1. **caption -> image retrieval R@1 / R@5** over the whole sample. Chance is
   1/N and 5/N. This is the headline: a collapsed tower cannot retrieve at all,
   and a better tower retrieves better, on a scale with no ceiling at 50%.
2. **pairwise accuracy against a random negative image** (seeded). Chance 0.5.
   Directly comparable to the SVO-Probes number.
3. **pairwise accuracy against the hardest confusable image** — the negative
   whose image embedding is closest to the true one under the model's own tower.
   A stress test, and model-relative by construction, so report it beside (2)
   rather than instead of it.

Also reports the image-embedding spread, so a weak result can be read as
"collapsed tower" versus "tower works, benchmark doesn't need it".

Usage:
    python -m qnlp.discoviz.diagnostic.image_side_eval <checkpoint> --task aro \
        --image-backbone ttn --text-backbone discocat -n 512 \
        --json results/image_side/aro_ttn.json
"""

import argparse
import json
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from qnlp.discoviz.diagnostic.image_ablation import TASKS, build_model_and_datasets, make_loader


def collect_embeddings(model, loader, device):
    """Head-projected, L2-normalised true-caption and image embeddings, in loader
    order. Rows whose text embedding is non-finite (an OOV symbol, or a
    contraction that overflowed) are dropped from both sides together."""
    caps, imgs = [], []
    with torch.no_grad():
        for batch in loader:
            images = batch["local_image_path"].to(device)
            out = model(images, batch["true_caption"])
            t = out["true_caption_embeddings"]
            i = out["image_embeddings"]
            ok = torch.isfinite(t).all(dim=-1) & torch.isfinite(i).all(dim=-1)
            caps.append(t[ok].float().cpu())
            imgs.append(i[ok].float().cpu())
    return F.normalize(torch.cat(caps), dim=-1), F.normalize(torch.cat(imgs), dim=-1)


def evaluate(caps: torch.Tensor, imgs: torch.Tensor, seed: int = 0) -> dict:
    n = len(caps)
    sim = caps @ imgs.t()  # [caption, image]
    diag = sim.diag()

    ranks = (sim > diag.unsqueeze(1)).sum(dim=1)  # how many images beat the true one
    r1 = (ranks == 0).float().mean().item()
    r5 = (ranks < 5).float().mean().item()

    g = torch.Generator().manual_seed(seed)
    offset = torch.randint(1, n, (n,), generator=g)
    rand_j = (torch.arange(n) + offset) % n
    rand_acc = (diag > sim[torch.arange(n), rand_j]).float().mean().item()

    # Hardest confusable image under this model's own tower.
    img_sim = imgs @ imgs.t()
    img_sim.fill_diagonal_(-2.0)
    hard_j = img_sim.argmax(dim=1)
    hard_acc = (diag > sim[torch.arange(n), hard_j]).float().mean().item()

    off = img_sim[img_sim > -1.5]
    cos = off.mean().item()
    # A collapsed tower makes every image-side number uninformative: if all image
    # embeddings are the same vector, retrieval is at chance no matter how good
    # the architecture is. So the verdict has to be read before the accuracy --
    # a weak result on a collapsed checkpoint says nothing about the tower.
    if cos > 0.9:
        verdict = "COLLAPSED TOWER — image-side numbers below are uninformative about the architecture"
    elif cos > 0.6:
        verdict = "partially collapsed — treat image-side numbers as a lower bound"
    else:
        verdict = "tower differentiates images — image-side numbers are meaningful"
    return {
        "collapse_verdict": verdict,
        "n": n,
        "caption_to_image_R@1": r1,
        "caption_to_image_R@5": r5,
        "R@1_chance": 1.0 / n,
        "R@5_chance": 5.0 / n,
        "pairwise_vs_random_negative": rand_acc,
        "pairwise_vs_hardest_negative": hard_acc,
        "pairwise_chance": 0.5,
        "true_pair_cosine_mean": diag.mean().item(),
        "image_pairwise_cos_mean": cos,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--task", choices=[k for k, v in TASKS.items() if v["kind"] == "caption_pair"], default="aro")
    ap.add_argument("-n", type=int, default=512)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--image-backbone", choices=["ttn", "clip", "dttn"], default=None)
    ap.add_argument("--text-backbone", choices=["discocat", "clip"], default=None)
    ap.add_argument("--dataset-suffix", default=None)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args()

    if args.image_backbone:
        os.environ["IMAGE_MODEL_IMAGE_BACKBONE"] = args.image_backbone
    if args.text_backbone:
        os.environ["TEXT_MODEL_TEXT_BACKBONE"] = args.text_backbone
    if args.dataset_suffix is not None:
        os.environ[f"{TASKS[args.task]['env_prefix']}DATASET_SUFFIX"] = args.dataset_suffix

    model, test_ds, device, meta = build_model_and_datasets(args.task, args.checkpoint)
    loader = make_loader(test_ds, args.n, args.batch_size)
    caps, imgs = collect_embeddings(model, loader, device)
    res = evaluate(caps, imgs)

    print("\n--- image-side evaluation ---")
    print(f"VERDICT: {res['collapse_verdict']}")
    for k, v in res.items():
        if k == "collapse_verdict":
            continue
        print(f"{k:32s} {v:.4f}" if isinstance(v, float) else f"{k:32s} {v}")

    out = {**meta, "image_side": res}
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(out, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
