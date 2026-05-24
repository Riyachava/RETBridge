import inspect
from typing import Dict, Optional

import torch
from torch import nn

from retbridge.features.flair_encoder import FlairFundusEncoder


def _make_flair_encoder(feature_dim: int, spatial_dim: int, finetune: bool):
    sig = inspect.signature(FlairFundusEncoder.__init__)
    kwargs = {"feature_dim": int(feature_dim), "spatial_dim": int(spatial_dim), "freeze": (not finetune)}
    if "weights_path" in sig.parameters:
        kwargs["weights_path"] = None
    if "weights_dir" in sig.parameters:
        kwargs["weights_dir"] = None
    return FlairFundusEncoder(**kwargs)


class EncoderOnlyFundusModel(nn.Module):
    def __init__(
        self,
        num_labels: int,
        feature_dim: int = 512,
        spatial_dim: int = 16,
        finetune_encoder: bool = False,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_labels = int(num_labels)
        self.feature_dim = int(feature_dim)
        self.spatial_dim = int(spatial_dim)

        self.encoder = _make_flair_encoder(
            feature_dim=self.feature_dim,
            spatial_dim=self.spatial_dim,
            finetune=finetune_encoder,
        )

        self.dropout = nn.Dropout(p=float(dropout)) if dropout and dropout > 0 else nn.Identity()
        self.classifier = nn.Linear(self.feature_dim, self.num_labels)

    def forward(self, batch: Dict[str, torch.Tensor], vessel_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        x = batch["image"]
        enc_out = self.encoder(x)
        g = enc_out["global_embed"]
        g = self.dropout(g)
        logits = self.classifier(g)
        return {"logits": logits}
