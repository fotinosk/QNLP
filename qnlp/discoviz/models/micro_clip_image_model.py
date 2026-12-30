"""
Small CLIP-style vision transformer, randomly initialised and TRAINED.

The image counterpart of MicroCLIPTextModel (clip_text_model.py): CLIP's vision
transformer scaled down to roughly the parameter count of the TTN image tower,
with a linear projection to `embedding_dim`. Nothing is pretrained or frozen.
It takes the same ImageNet-normalised input as the TTN tower, so no transform
changes. The defaults (240 wide, 10 layers, 8 heads, 8px patches at 64px) give
7,128,960 parameters at embedding_dim 512, against 7,103,126 for the TTN.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPVisionConfig, CLIPVisionModelWithProjection


class MicroCLIPImageModel(nn.Module):
    def __init__(
        self,
        embedding_dim: int,
        width: int = 240,
        layers: int = 10,
        heads: int = 8,
        image_size: int = 64,
        patch_size: int = 8,
    ):
        super().__init__()
        config = CLIPVisionConfig(
            hidden_size=width,
            intermediate_size=4 * width,
            num_hidden_layers=layers,
            num_attention_heads=heads,
            image_size=image_size,
            patch_size=patch_size,
            projection_dim=embedding_dim,
        )
        self.model = CLIPVisionModelWithProjection(config)
        self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        out = self.model(pixel_values=x).image_embeds
        return F.normalize(out, p=2, dim=-1) if normalize else out
