from typing import Dict, Optional
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class FlairFundusEncoder(nn.Module):
    def __init__(
        self,
        feature_dim: int = 512,
        spatial_dim: int = 16,
        freeze: bool = True,
        weights_dir: Optional[str] = None,
    ):
        super().__init__()
        self.feature_dim = feature_dim
        self.spatial_dim = spatial_dim
        self.freeze = freeze

        if weights_dir is None:
            repo_root = Path(__file__).resolve().parents[2]
            weights_dir = str(repo_root / "pretrained" / "FLAIR")

        from flair import FLAIRModel
        self.flair = FLAIRModel.from_pretrained(weights_dir)

        self.visual = self._get_visual_backbone(self.flair)

        if self.freeze:
            for p in self.visual.parameters():
                p.requires_grad = False

        self.proj = None
        self._cached_feat = None

        feat_module = self._find_feat_module(self.visual)
        if feat_module is not None:
            feat_module.register_forward_hook(self._feat_hook)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.visual.eval()
        return self

    def _get_visual_backbone(self, flair_model: nn.Module) -> nn.Module:
        for name in ["image_model", "vision_model", "visual", "image_encoder", "vision_encoder"]:
            if hasattr(flair_model, name):
                m = getattr(flair_model, name)
                if hasattr(m, "model") and isinstance(getattr(m, "model"), nn.Module):
                    return getattr(m, "model")
                if isinstance(m, nn.Module):
                    return m

        for _, mod in flair_model.named_modules():
            if hasattr(mod, "layer4") and isinstance(mod, nn.Module):
                return mod

        return flair_model

    def _find_feat_module(self, visual: nn.Module) -> Optional[nn.Module]:
        if hasattr(visual, "layer4") and isinstance(getattr(visual, "layer4"), nn.Module):
            return getattr(visual, "layer4")
        return None

    def _feat_hook(self, module: nn.Module, inp, out):
        if torch.is_tensor(out) and out.dim() == 4:
            self._cached_feat = out

    def _ensure_proj(self, in_channels: int, device: torch.device):
        if self.proj is None or self.proj.in_channels != in_channels:
            self.proj = nn.Conv2d(in_channels, self.feature_dim, kernel_size=1, bias=False).to(device)
            if self.freeze:
                for p in self.proj.parameters():
                    p.requires_grad = False

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.freeze:
            self.visual.eval()

        self._cached_feat = None
        out = self.visual(x)

        feat = self._cached_feat
        if feat is None:
            if torch.is_tensor(out) and out.dim() == 4:
                feat = out
            else:
                raise RuntimeError("Could not extract a 4D feature map from FLAIR visual backbone.")

        self._ensure_proj(feat.shape[1], feat.device)
        feat_map = self.proj(feat)
        feat_map = F.adaptive_avg_pool2d(feat_map, (self.spatial_dim, self.spatial_dim))
        global_embed = feat_map.mean(dim=[2, 3])
        global_embed = F.normalize(global_embed, dim=-1)

        return {"feat_map": feat_map, "global_embed": global_embed}


class FlairTextEncoder(nn.Module):
    """Dummy text encoder interface for anchors.

    In real use, this would wrap FLAIR's text tower.
    """

    def __init__(self, vocab_size: int = 1024, hidden_dim: int = 512, freeze: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, hidden_dim)
        if freeze:
            for p in self.emb.parameters():
                p.requires_grad = False

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B,L]
        e = self.emb(token_ids)  # [B,L,D]
        return e.mean(dim=1)     # [B,D]
