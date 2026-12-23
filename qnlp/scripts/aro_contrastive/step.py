import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from qnlp.core.training.batch_utils import drop_nonfinite_rows
from qnlp.core.training.losses.contrastive import ContrastiveLoss


class AROContrastiveStep:
    """
    TrainingStep for contrastive VLM training on ARO-style batches.

    Expects batch keys:
        local_image_path:      Tensor [B, C, H, W]
        true_caption:          list of (diagram_str, [Symbol, ...]) — length B
        false_caption:         list of (diagram_str, [Symbol, ...]) — length B

    Returns (loss, metrics) where all metric tensors are on-device.
    Augments ContrastiveLoss metrics with cosine-similarity diagnostics.
    """

    def __init__(self, loss_fn: ContrastiveLoss, device: torch.device):
        self.loss_fn = loss_fn
        self.device = device

    def __call__(
        self,
        model: nn.Module,
        batch: dict,
        train: bool,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        images = batch["local_image_path"].to(self.device)
        true_captions = batch["true_caption"]
        false_captions = batch["false_caption"]

        outputs = model(images, true_captions, false_captions)

        # Drop diagrams skipped during non-linear contraction (NaN embeddings) from
        # image/true/false together, keeping the triple aligned.
        outputs, n_dropped = drop_nonfinite_rows(
            outputs, ["image_embeddings", "true_caption_embeddings", "false_caption_embeddings"]
        )

        # Whole batch skipped — return a grad-connected zero so backward is a no-op.
        if outputs["image_embeddings"].shape[0] == 0:
            return torch.zeros((), device=self.device, requires_grad=True), {
                "n_skipped": images.new_tensor(float(n_dropped))
            }

        loss, metrics = self.loss_fn(outputs)
        if n_dropped:
            metrics["n_skipped"] = images.new_tensor(float(n_dropped))

        with torch.no_grad():
            pos_sim = F.cosine_similarity(outputs["true_caption_embeddings"], outputs["image_embeddings"])
            neg_sim = F.cosine_similarity(outputs["false_caption_embeddings"], outputs["image_embeddings"])
            metrics["true_cosine_mean"] = pos_sim.mean()
            metrics["false_cosine_mean"] = neg_sim.mean()
            metrics["hard_neg_acc"] = (pos_sim > neg_sim).float().mean()

            # docs/logs/ttn_cifar_experiments.md Track 1: the actual readout for whether
            # the image tower is collapsing to a constant vector under this
            # triplet_weight. Near 1.0 means every image in the batch embeds
            # near-identically -- exactly the failure image_ablation.py found
            # at triplet_weight=40000 (pairwise cos 1.0000, real/shuffled/zeroed
            # all identical). This is the metric to watch during training, not
            # just at eval time via image_ablation.py.
            B = outputs["image_embeddings"].shape[0]
            if B > 1:
                img_n = outputs["image_embeddings"]
                off_diag = ~torch.eye(B, dtype=torch.bool, device=img_n.device)
                metrics["image_pairwise_cos_mean"] = (img_n @ img_n.t())[off_diag].mean()

            # Surface the non-linear contraction gate so its trajectory is logged
            # per epoch — it's the verdict on whether non-linearity is being used.
            gate = getattr(model.text_model, "nonlinear_gate", None)
            if gate is not None:
                metrics["nonlinear_gate"] = gate.detach()

        return loss, metrics
