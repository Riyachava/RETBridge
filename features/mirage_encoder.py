from typing import Dict

import torch
import torch.nn as nn


class MirageOCTEncoder(nn.Module):
    """Minimal wrapper for a MIRAGE-like OCT encoder.

    Placeholder implementation: projects OCT images to a fixed number of tokens.
    """

    def __init__(self, token_dim: int = 512, num_tokens: int = 196, freeze: bool = True):
        super().__init__()
        self.token_dim = token_dim
        self.num_tokens = num_tokens
        self.conv = nn.Sequential(
            nn.Conv2d(1, token_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(token_dim, token_dim, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        if freeze:
            for p in self.conv.parameters():
                p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # x: [B,1,H,W] or [B,3,H,W]; convert to 1-channel if needed
        if x.size(1) == 3:
            x = x.mean(dim=1, keepdim=True)
        feat = self.conv(x)  # [B,D,H,W]
        B, D, H, W = feat.shape
        tokens = feat.view(B, D, -1).permute(0, 2, 1)  # [B,H*W,D]
        if tokens.size(1) > self.num_tokens:
            tokens = tokens[:, : self.num_tokens]
        global_embed = tokens.mean(dim=1)
        return {"tokens": tokens, "global_embed": global_embed}
