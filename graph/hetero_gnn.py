from typing import Dict, Tuple

import torch
from torch import nn
from torch_geometric.nn import HeteroConv, GATConv


class HeteroGNN(nn.Module):
    """Lightweight heterogeneous GAT-based GNN."""

    def __init__(
        self,
        metadata: Tuple,
        hidden_dim: int = 512,
        num_layers: int = 2,
        heads: int = 2,
    ):
        super().__init__()
        node_types, edge_types = metadata
        self.hidden_dim = hidden_dim

        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            convs = {}
            for srctype, rel, dsttype in edge_types:
                convs[(srctype, rel, dsttype)] = GATConv(
                    (-1, -1), hidden_dim, heads=heads, add_self_loops=False, concat=False
                )
            self.layers.append(HeteroConv(convs, aggr="mean"))
        self.act = nn.GELU()

    def forward(self, x_dict, edge_index_dict):
        h = x_dict
        for layer in self.layers:
            h = layer(h, edge_index_dict)
            h = {ntype: self.act(x) for ntype, x in h.items()}
        return h


class GraphReadout(nn.Module):
    """Mean pooling over node types, followed by linear projection."""

    def __init__(self, hidden_dim: int, node_types: Dict[str, int]):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.node_types = list(node_types.keys())
        self.fc = nn.Linear(hidden_dim * len(self.node_types), hidden_dim)

    def forward(self, h_dict: Dict[str, torch.Tensor]) -> torch.Tensor:
        device = next(iter(h_dict.values())).device
        pooled = []
        for ntype in self.node_types:
            if ntype in h_dict and h_dict[ntype].size(0) > 0:
                pooled.append(h_dict[ntype].mean(dim=0, keepdim=True))
            else:
                pooled.append(torch.zeros(1, self.hidden_dim, device=device))
        cat = torch.cat(pooled, dim=-1)
        return self.fc(cat)
