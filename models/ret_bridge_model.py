from typing import Dict, Any, Optional, List
from pathlib import Path

import torch
from torch import nn

from retbridge.features.flair_encoder import FlairFundusEncoder
from retbridge.features.mirage_encoder import MirageOCTEncoder
from retbridge.text_anchors.anchors import AnchorSet
from retbridge.graph.builder import FundusGraphBuilder, OCTGraphBuilder
from retbridge.graph.hetero_gnn import HeteroGNN, GraphReadout


class RETBridgeFundusModel(nn.Module):
    """RET-Bridge graph model for fundus datasets (ODIR, APTOS)."""

    def __init__(self, num_labels: int, d_model: int = 512):
        super().__init__()
        self.num_labels = num_labels
        self.d_model = d_model

        weights_dir = Path(__file__).resolve().parents[2] / "pretrained" / "FLAIR"
        self.encoder = FlairFundusEncoder(feature_dim=d_model, spatial_dim=16, freeze = True, weights_dir = str(weights_dir))
        self.anchor_set = AnchorSet()
        self.anchor_embs = nn.Parameter(self.anchor_set.get_embeddings(), requires_grad=False)

        self.graph_builder = FundusGraphBuilder(d_model=d_model)
        self.gnn: Optional[HeteroGNN] = None
        self.readout: Optional[GraphReadout] = None
        self.classifier = nn.Linear(d_model, num_labels)

    def _ensure_gnn(self, graph, device:torch.device) -> None:
        if self.gnn is None:
            metadata = graph.metadata()
            self.gnn = HeteroGNN(metadata=metadata, hidden_dim=self.d_model).to(device)
            node_types = {ntype: 1 for ntype in graph.node_types}
            self.readout = GraphReadout(hidden_dim=self.d_model, node_types=node_types).to(device)

    def forward(
        self,
        batch: Dict[str, Any],
        vessel_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, Any]:
        imgs = batch["image"]  # [B,3,H,W]
        B = imgs.size(0)
        device = imgs.device
        anchor_embs = self.anchor_embs.to(device)

        enc = self.encoder(imgs)        # feat_map, global_embed
        feat_map = enc["feat_map"]      # [B,D,H',W']

        logits_list: List[torch.Tensor] = []
        graphs = []
        for b in range(B):
            fm = feat_map[b]           # [D,H',W']
            vm = None
            if vessel_mask is not None:
                vm = vessel_mask[b]    # [1,H,W] or resized outside
            g = self.graph_builder(fm, vm, anchor_embs).to(device)
            self._ensure_gnn(g, device)
            h_dict = self.gnn(g.x_dict, g.edge_index_dict)
            pooled = self.readout(h_dict)      # [1,D]
            logit = self.classifier(pooled)    # [1,num_labels]
            logits_list.append(logit)
            graphs.append(g)

        logits = torch.cat(logits_list, dim=0)
        return {"logits": logits, "graphs": graphs}


class RETBridgeOCTModel(nn.Module):
    """RET-Bridge graph model for OCT2017."""

    def __init__(self, num_classes: int = 4, d_model: int = 512):
        super().__init__()
        self.num_classes = num_classes
        self.d_model = d_model

        self.encoder = MirageOCTEncoder(token_dim=d_model, num_tokens=196)
        self.anchor_set = AnchorSet()
        self.anchor_embs = nn.Parameter(self.anchor_set.get_embeddings(), requires_grad=False)

        self.graph_builder = OCTGraphBuilder(d_model=d_model)
        self.gnn: Optional[HeteroGNN] = None
        self.readout: Optional[GraphReadout] = None
        self.classifier = nn.Linear(d_model, num_classes)

    def _ensure_gnn(self, graph, device:torch.device) -> None:
        if self.gnn is None:
            metadata = graph.metadata()
            self.gnn = HeteroGNN(metadata=metadata, hidden_dim=self.d_model).to(device)
            node_types = {ntype: 1 for ntype in graph.node_types}
            self.readout = GraphReadout(hidden_dim=self.d_model, node_types=node_types).to(device)

    def forward(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        imgs = batch["image"]  # [B,1,H,W] or [B,3,H,W]
        B = imgs.size(0)
        device = imgs.device
        anchor_embs = self.anchor_embs.to(device)

        enc = self.encoder(imgs)
        tokens = enc["tokens"]  # [B,N,D]

        logits_list: List[torch.Tensor] = []
        graphs = []
        for b in range(B):
            tok = tokens[b]  # [N,D]
            g = self.graph_builder(tok, anchor_embs).to(device)
            self._ensure_gnn(g, device)
            h_dict = self.gnn(g.x_dict, g.edge_index_dict)
            pooled = self.readout(h_dict)
            logit = self.classifier(pooled)
            logits_list.append(logit)
            graphs.append(g)

        logits = torch.cat(logits_list, dim=0)
        return {"logits": logits, "graphs": graphs}
