from typing import Dict

import torch
import torch.nn.functional as F


def anchor_distributions(
    z_f: torch.Tensor,      # [B,D]
    z_o: torch.Tensor,      # [B,D]
    anchor_embs: torch.Tensor,   # [M,D]
    tau: float = 0.07,
) -> Dict[str, torch.Tensor]:
    a = F.normalize(anchor_embs, p=2, dim=-1)       # [M,D]
    zf = F.normalize(z_f, p=2, dim=-1)              # [B,D]
    zo = F.normalize(z_o, p=2, dim=-1)
    s_f = zf @ a.t() / tau
    s_o = zo @ a.t() / tau
    p_f = F.softmax(s_f, dim=-1)
    p_o = F.softmax(s_o, dim=-1)
    return {"p_f": p_f, "p_o": p_o}


def anchor_consistency_loss(p_f: torch.Tensor, p_o: torch.Tensor) -> torch.Tensor:
    eps = 1e-8
    pf = p_f.clamp_min(eps)
    po = p_o.clamp_min(eps)
    kl_f_o = (pf * (pf.log() - po.log())).sum(dim=-1).mean()
    kl_o_f = (po * (po.log() - pf.log())).sum(dim=-1).mean()
    return kl_f_o + kl_o_f


def info_nce_node_anchor(
    node_feats: torch.Tensor,   # [N,D]
    anchor_embs: torch.Tensor,  # [M,D]
    tau: float = 0.07,
) -> torch.Tensor:
    if node_feats.numel() == 0:
        return torch.tensor(0.0, device=anchor_embs.device)

    x = F.normalize(node_feats, p=2, dim=-1)
    a = F.normalize(anchor_embs, p=2, dim=-1)
    sim = x @ a.t() / tau
    # positive anchor: argmax
    pos_idx = sim.argmax(dim=1)
    pos = sim[torch.arange(sim.size(0), device=sim.device), pos_idx]
    log_prob = pos - torch.logsumexp(sim, dim=-1)
    return -log_prob.mean()
