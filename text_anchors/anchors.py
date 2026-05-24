from dataclasses import dataclass
from typing import List, Optional

import torch

from retbridge.features.flair_encoder import FlairTextEncoder


@dataclass
class TextAnchor:
    id: str
    phrase: str
    category: str  # e.g. "lesion", "layer", "global"


DEFAULT_ANCHORS: List[TextAnchor] = [
    TextAnchor("ma", "microaneurysms", "lesion"),
    TextAnchor("he", "retinal hemorrhages", "lesion"),
    TextAnchor("ex", "hard exudates", "lesion"),
    TextAnchor("cme", "macular edema", "lesion"),
    TextAnchor("nv", "neovascularization", "lesion"),
    TextAnchor("dr", "diabetic retinopathy", "global"),
    TextAnchor("gl", "glaucoma", "global"),
    TextAnchor("amd", "age related macular degeneration", "global"),
]


class AnchorSet:
    """Holds a small set of clinical text anchors and their embeddings."""

    def __init__(
        self,
        text_encoder: Optional[FlairTextEncoder] = None,
        device: Optional[str] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        if text_encoder is None:
            text_encoder = FlairTextEncoder(hidden_dim=512)
        self.text_encoder = text_encoder.to(self.device)

        self.anchors: List[TextAnchor] = DEFAULT_ANCHORS
        # For simplicity, we fake token IDs as 0..M-1 with length 1
        M = len(self.anchors)
        token_ids = torch.arange(M, device=self.device).unsqueeze(1)  # [M,1]
        with torch.no_grad():
            emb = self.text_encoder(token_ids)  # [M,D]
        self.embeddings = emb  # [M,D]

    def get_embeddings(self) -> torch.Tensor:
        return self.embeddings

    def num_anchors(self) -> int:
        return self.embeddings.size(0)
