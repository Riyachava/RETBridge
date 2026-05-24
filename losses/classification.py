import torch
from torch import nn
import torch.nn.functional as F


class MultiLabelLoss(nn.Module):
    """BCEWithLogits for ODIR-5K multi-label classification."""

    def __init__(self):
        super().__init__()
        self.crit = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.crit(logits, labels)


class MultiClassLoss(nn.Module):
    """Cross-entropy for APTOS / OCT2017 multi-class classification."""

    def __init__(self, weight: torch.Tensor = None):
        super().__init__()
        self.crit = nn.CrossEntropyLoss(weight=weight)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.crit(logits, labels.long())


def ordinal_regression_loss(
    logits: torch.Tensor, labels: torch.Tensor, num_classes: int
) -> torch.Tensor:
    """Optional ordinal loss for DR grading.

    Treat class k as K-1 binary thresholds.
    """
    device = logits.device
    K = num_classes
    thresholds = torch.arange(K - 1, device=device).float()
    y = labels.float().unsqueeze(1)
    y_bin = (y > thresholds).float()
    logits_ord = logits[:, : K - 1]
    return F.binary_cross_entropy_with_logits(logits_ord, y_bin)
