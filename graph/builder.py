from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData


class FundusGraphBuilder(nn.Module):
    """Build lesion/vessel/text graph for a single fundus image."""

    def __init__(
        self,
        d_model: int = 512,
        max_lesions: int = 128,
        max_vessels: int = 256,
        k_nn: int = 8,
        k_text: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.max_lesions = max_lesions
        self.max_vessels = max_vessels
        self.k_nn = k_nn
        self.k_text = k_text

        self.lesion_proj = nn.Linear(d_model, d_model)
        self.vessel_proj = nn.Linear(d_model, d_model)

    @torch.no_grad()
    def forward(
        self,
        fundus_feat_map: torch.Tensor,     # [D,H',W']
        vessel_mask: Optional[torch.Tensor],
        anchor_embs: torch.Tensor,         # [M,D]
    ) -> HeteroData:
        device = fundus_feat_map.device
        D, Hf, Wf = fundus_feat_map.shape
        M, D2 = anchor_embs.shape
        assert D == self.d_model, "fundus_feat_map channel dim must equal d_model"
        assert D2 == self.d_model, "anchor_embs dim must equal d_model"

        data = HeteroData()

        # Lesion nodes: top-K locations by L2 norm
        feat_flat = fundus_feat_map.view(D, -1).t()  # [H'*W',D]
        scores = feat_flat.norm(dim=1)
        k_les = min(self.max_lesions, feat_flat.size(0))
        _, topk_idx = torch.topk(scores, k_les, dim=0)
        lesion_feats = self.lesion_proj(feat_flat[topk_idx])  # [k_les,D]
        lesion_feats = F.normalize(lesion_feats, p=2, dim=-1)
        data["lesion"].x = lesion_feats

        # Vessel nodes (if mask available)
        if vessel_mask is not None:
            vm = F.interpolate(vessel_mask.unsqueeze(0), size=(Hf, Wf), mode="nearest")[0, 0]
            coords = torch.nonzero(vm > 0.5, as_tuple=False)
            if coords.numel() > 0:
                Nv = min(self.max_vessels, coords.size(0))
                perm = torch.randperm(coords.size(0), device=device)[:Nv]
                coords = coords[perm]
                y, x = coords[:, 0], coords[:, 1]
                v_feats = fundus_feat_map[:, y, x].t()  # [Nv,D]
                v_feats = self.vessel_proj(v_feats)
                v_feats = F.normalize(v_feats, p=2, dim=-1)
                data["vessel"].x = v_feats

        # Text nodes
        text_feats = F.normalize(anchor_embs.to(device), p=2, dim=-1)
        data["text"].x = text_feats

        # Edges
        if data["lesion"].x.size(0) > 1:
            data["lesion", "to", "lesion"].edge_index = self._knn_edges(
                data["lesion"].x
            )
        if "vessel" in data.node_types and data["vessel"].x.size(0) > 1:
            data["vessel", "to", "vessel"].edge_index = self._knn_edges(
                data["vessel"].x
            )
            # lesion-vessel bipartite
            lv = self._bipartite_knn_edges(data["lesion"].x, data["vessel"].x, k=4)
            data["lesion", "to", "vessel"].edge_index = lv
            data["vessel", "to", "lesion"].edge_index = lv.flip(0)

        # text-lesion
        tl = self._bipartite_knn_edges(text_feats, data["lesion"].x, k=self.k_text)
        data["text", "to", "lesion"].edge_index = tl
        data["lesion", "to", "text"].edge_index = tl.flip(0)

        if "vessel" in data.node_types:
            tv = self._bipartite_knn_edges(text_feats, data["vessel"].x, k=self.k_text)
            data["text", "to", "vessel"].edge_index = tv
            data["vessel", "to", "text"].edge_index = tv.flip(0)

        return data

    def _knn_edges(self, x: torch.Tensor) -> torch.Tensor:
        N = x.size(0)
        sim = x @ x.t()
        sim.fill_diagonal_(-1.0)
        k = min(self.k_nn, max(N - 1, 1))
        _, idx = torch.topk(sim, k=k, dim=1)
        src = torch.arange(N, device=x.device).unsqueeze(1).expand_as(idx)
        return torch.stack([src.reshape(-1), idx.reshape(-1)], dim=0)

    def _bipartite_knn_edges(
        self, xs: torch.Tensor, xt: torch.Tensor, k: int
    ) -> torch.Tensor:
        Ns, Nt = xs.size(0), xt.size(0)
        if Ns == 0 or Nt == 0:
            return torch.empty(2, 0, dtype=torch.long, device=xs.device)
        sim = xs @ xt.t()
        k = min(k, Nt)
        _, idx = torch.topk(sim, k=k, dim=1)
        src = torch.arange(Ns, device=xs.device).unsqueeze(1).expand_as(idx)
        return torch.stack([src.reshape(-1), idx.reshape(-1)], dim=0)


class OCTGraphBuilder(nn.Module):
    """Build OCT/text graph for a single OCT scan."""

    def __init__(self, d_model: int = 512, k_text: int = 4):
        super().__init__()
        self.d_model = d_model
        self.k_text = k_text
        self.proj = nn.Linear(d_model, d_model)

    @torch.no_grad()
    def forward(
        self,
        oct_tokens: torch.Tensor,    # [N,D]
        anchor_embs: torch.Tensor,   # [M,D]
        grid_shape: Optional[Tuple[int, int]] = None,
    ) -> HeteroData:
        device = oct_tokens.device
        N, D0 = oct_tokens.shape
        M, D = anchor_embs.shape
        assert D0 == self.d_model

        data = HeteroData()
        z_oct = F.normalize(self.proj(oct_tokens), p=2, dim=-1)
        z_txt = F.normalize(anchor_embs.to(device), p=2, dim=-1)

        data["oct"].x = z_oct
        data["text"].x = z_txt

        # simple linear adjacency for OCT tokens
        if N > 1:
            src = torch.arange(0, N - 1, device=device)
            tgt = src + 1
            e = torch.stack([torch.cat([src, tgt]), torch.cat([tgt, src])], dim=0)
            data["oct", "to", "oct"].edge_index = e

        ot = self._bipartite_knn_edges(z_oct, z_txt, k=self.k_text)
        data["oct", "to", "text"].edge_index = ot
        data["text", "to", "oct"].edge_index = ot.flip(0)
        return data

    def _bipartite_knn_edges(
        self, xs: torch.Tensor, xt: torch.Tensor, k: int
    ) -> torch.Tensor:
        Ns, Nt = xs.size(0), xt.size(0)
        if Ns == 0 or Nt == 0:
            return torch.empty(2, 0, dtype=torch.long, device=xs.device)
        sim = xs @ xt.t()
        k = min(k, Nt)
        _, idx = torch.topk(sim, k=k, dim=1)
        src = torch.arange(Ns, device=xs.device).unsqueeze(1).expand_as(idx)
        return torch.stack([src.reshape(-1), idx.reshape(-1)], dim=0)
