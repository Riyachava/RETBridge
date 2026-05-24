import os
import sys
import argparse
import json
import time
import random
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

try:
    from torchvision import transforms, datasets, models
except Exception as e:
    raise RuntimeError("torchvision is required for OCT training") from e

from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.metrics import roc_auc_score

try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    wandb = None
    _WANDB_AVAILABLE = False


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_transforms(img_size: int, augment: bool, to_rgb: bool) -> transforms.Compose:
    ops: List[Any] = [transforms.Resize((img_size, img_size))]
    if to_rgb:
        ops.append(transforms.Lambda(lambda im: im.convert("RGB")))
    else:
        ops.append(transforms.Lambda(lambda im: im.convert("L")))
    if augment:
        ops += [transforms.RandomHorizontalFlip(p=0.5), transforms.RandomRotation(10)]
    ops.append(transforms.ToTensor())
    return transforms.Compose(ops)


class TorchvisionClassifierWrapper(nn.Module):
    """Wrap a torchvision image classifier into dict-in/dict-out."""
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        x = batch["image"]
        return {"logits": self.backbone(x)}


def build_torchvision_classifier(
    arch: str,
    num_classes: int,
    pretrained: bool,
    finetune_encoder: bool
) -> nn.Module:
    arch = arch.lower()

    if arch == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet50(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        if not finetune_encoder:
            for p in m.parameters():
                p.requires_grad = False
            for p in m.fc.parameters():
                p.requires_grad = True
        return m

    if arch == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        if not finetune_encoder:
            for p in m.parameters():
                p.requires_grad = False
            for p in m.fc.parameters():
                p.requires_grad = True
        return m

    if arch == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = models.efficientnet_b0(weights=weights)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        if not finetune_encoder:
            for p in m.parameters():
                p.requires_grad = False
            for p in m.classifier.parameters():
                p.requires_grad = True
        return m

    raise ValueError(f"Unsupported arch: {arch}")


import inspect
from torch import nn

class RETBridgeOCTGraphModel(nn.Module):
    """
    Graph model for OCT:
      - encoder -> tokens
      - build hetero graph: OCT token nodes + text anchor nodes
      - hetero GNN -> readout -> classifier

    This version is robust to minor signature differences in your repo.
    It initializes everything needed so self.encoder exists.
    """
    def __init__(self, num_classes: int, finetune_encoder: bool = False):
        super().__init__()
        self.num_classes = int(num_classes)
        self.finetune_encoder = bool(finetune_encoder)

        # --- Encoder (MIRAGE) ---
        from retbridge.features.mirage_encoder import MirageOCTEncoder
        enc_sig = inspect.signature(MirageOCTEncoder.__init__).parameters

        enc_kwargs = {}
        # common freeze flags across repos
        if "freeze" in enc_sig:
            enc_kwargs["freeze"] = (not self.finetune_encoder)
        elif "frozen" in enc_sig:
            enc_kwargs["frozen"] = (not self.finetune_encoder)

        # optional sizing args (only passed if supported)
        if "token_dim" in enc_sig:
            enc_kwargs["token_dim"] = 512
        if "num_tokens" in enc_sig:
            enc_kwargs["num_tokens"] = 196

        self.encoder = MirageOCTEncoder(**enc_kwargs)

        # --- Text anchors ---
        from retbridge.text_anchors.anchors import AnchorSet
        self.anchor_set = AnchorSet()
        anchor_embs = self.anchor_set.get_embeddings()  # [M, D_anchor]
        self.register_buffer("anchor_embs_raw", anchor_embs, persistent=False)
        self.anchor_proj = None  # created lazily if dims mismatch

        # --- Graph / GNN / heads (lazy because we want to infer D from tokens) ---
        self.graph_builder = None
        self.gnn = None
        self.readout = None
        self.classifier = None

        # sensible defaults
        self._gnn_layers = 2
        self._gnn_heads = 4
        self._gnn_dropout = 0.1

    def _get_tokens(self, enc_out):
        # encoder may return dict or tensor
        if isinstance(enc_out, dict):
            if "tokens" in enc_out:
                return enc_out["tokens"]
            if "patch_tokens" in enc_out:
                return enc_out["patch_tokens"]
            if "x" in enc_out:
                return enc_out["x"]
            raise KeyError(f"Encoder output dict keys not recognized: {list(enc_out.keys())}")
        return enc_out

    def _ensure_graph_modules(self, token_dim: int, example_graph, device: torch.device):
        # GraphBuilder
        if self.graph_builder is None:
            from retbridge.graph.builder import OCTGraphBuilder
            gb_sig = inspect.signature(OCTGraphBuilder.__init__).parameters
            gb_kwargs = {}
            if "d_model" in gb_sig:
                gb_kwargs["d_model"] = int(token_dim)
            elif "hidden_dim" in gb_sig:
                gb_kwargs["hidden_dim"] = int(token_dim)
            self.graph_builder = OCTGraphBuilder(**gb_kwargs)

            # If builder has a projection, avoid extra matmul unless you need it
            if hasattr(self.graph_builder, "proj"):
                try:
                    self.graph_builder.proj = nn.Identity()
                except Exception:
                    pass

        # GNN + readout
        if self.gnn is None or self.readout is None:
            from retbridge.graph.hetero_gnn import HeteroGNN, GraphReadout
            meta = example_graph.metadata()

            import inspect
            # Build kwargs based on YOUR repo's HeteroGNN signature
            meta = example_graph.metadata()
            gnn_params = inspect.signature(HeteroGNN.__init__).parameters
            gnn_kw = {}

            # hidden dim arg name varies across repos
            for k in ("hidden_channels","hidden_dim","hidden_size","d_model","dim","channels","in_channels","out_channels"):
                if k in gnn_params:
                    gnn_kw[k] = int(token_dim)
                    break

            # layers
            for k in ("num_layers","n_layers","layers","depth"):
                if k in gnn_params:
                    gnn_kw[k] = int(self._gnn_layers)
                    break

            # heads
            for k in ("heads","num_heads","n_heads","attention_heads"):
                if k in gnn_params:
                    gnn_kw[k] = int(self._gnn_heads)
                    break

            # dropout
            for k in ("dropout","attn_dropout","p_dropout","drop"):
                if k in gnn_params:
                    gnn_kw[k] = float(self._gnn_dropout)
                    break

            self.gnn = HeteroGNN(meta, **gnn_kw).to(device)

            import inspect

            meta = example_graph.metadata()

            from retbridge.graph.hetero_gnn import HeteroGNN, GraphReadout

            # ---- HeteroGNN: pass only args that exist in your repo's signature ----
            gnn_params = inspect.signature(HeteroGNN.__init__).parameters
            gnn_kw = {}

            # hidden dimension name differs across repos
            for k in ("hidden_channels", "hidden_dim", "hidden_size", "d_model", "dim", "channels", "out_channels"):
                if k in gnn_params:
                    gnn_kw[k] = int(token_dim)
                    break

            # number of layers name differs
            for k in ("num_layers", "n_layers", "layers", "depth"):
                if k in gnn_params:
                    gnn_kw[k] = int(self._gnn_layers)
                    break

            # heads name differs
            for k in ("heads", "num_heads", "n_heads", "attention_heads"):
                if k in gnn_params:
                    gnn_kw[k] = int(self._gnn_heads)
                    break

            # dropout name differs
            for k in ("dropout", "attn_dropout", "p_dropout", "drop"):
                if k in gnn_params:
                    gnn_kw[k] = float(self._gnn_dropout)
                    break

            import inspect
            # Build kwargs based on YOUR repo's HeteroGNN signature
            meta = example_graph.metadata()
            gnn_params = inspect.signature(HeteroGNN.__init__).parameters
            gnn_kw = {}

            # hidden dim arg name varies across repos
            for k in ("hidden_channels","hidden_dim","hidden_size","d_model","dim","channels","in_channels","out_channels"):
                if k in gnn_params:
                    gnn_kw[k] = int(token_dim)
                    break

            # layers
            for k in ("num_layers","n_layers","layers","depth"):
                if k in gnn_params:
                    gnn_kw[k] = int(self._gnn_layers)
                    break

            # heads
            for k in ("heads","num_heads","n_heads","attention_heads"):
                if k in gnn_params:
                    gnn_kw[k] = int(self._gnn_heads)
                    break

            # dropout
            for k in ("dropout","attn_dropout","p_dropout","drop"):
                if k in gnn_params:
                    gnn_kw[k] = float(self._gnn_dropout)
                    break

            self.gnn = HeteroGNN(meta, **gnn_kw).to(device)

            # ---- GraphReadout: same idea ----
            ro_params = inspect.signature(GraphReadout.__init__).parameters
            ro_kw = {}
            for k in ("hidden_channels", "hidden_dim", "hidden_size", "d_model", "dim", "in_channels", "channels"):
                if k in ro_params:
                    ro_kw[k] = int(token_dim)
                    break

            node_types = meta[0] if isinstance(meta, (tuple, list)) else meta
            # ---- GraphReadout signature differs across repos (some use (hidden_dim, node_types), others (node_types, hidden_dim)) ----
            import inspect
            ro_params = inspect.signature(GraphReadout.__init__).parameters
            ro_names = [n for n in ro_params.keys() if n != "self"]

            # remove potential duplicates from ro_kw
            for _k in ("node_types","hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels"):
                ro_kw.pop(_k, None)

            dim_keys = ("hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels")
            dim_key = next((k for k in dim_keys if k in ro_params), None)

            # Decide positional order if possible
            if len(ro_names) >= 2 and ro_names[0] in dim_keys and ro_names[1] == "node_types":
                node_types_arg = example_graph.x_dict if hasattr(example_graph, 'x_dict') else {nt: None for nt in node_types}
                # --- Robust GraphReadout init (your repo requires node_types dict-like) ---
                import inspect
                ro_params = inspect.signature(GraphReadout.__init__).parameters
                ro_names = [n for n in ro_params.keys() if n != "self"]

                # Prefer dict of node types from hetero graph (works with .keys())
                node_types_arg = getattr(example_graph, "x_dict", None)
                if node_types_arg is None:
                    nts = meta[0] if isinstance(meta, (tuple, list)) else meta
                    node_types_arg = {nt: None for nt in nts}

                # Clean ro_kw to avoid duplicate hidden_dim / node_types
                ro_kw_clean = dict(ro_kw) if "ro_kw" in locals() else {}
                for k in ("node_types","hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels"):
                    ro_kw_clean.pop(k, None)

                dim_keys = ("hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels")

                # Decide positional order if signature exposes it
                if len(ro_names) >= 2 and ro_names[0] in dim_keys and ro_names[1] == "node_types":
                    self.readout = GraphReadout(int(token_dim), node_types_arg, **ro_kw_clean).to(device)
                elif len(ro_names) >= 2 and ro_names[0] == "node_types" and ro_names[1] in dim_keys:
                    self.readout = GraphReadout(node_types_arg, int(token_dim), **ro_kw_clean).to(device)
                else:
                    # Keyword fallback
                    kw = dict(ro_kw_clean)
                    if "node_types" in ro_params:
                        kw["node_types"] = node_types_arg
                    dk = next((k for k in dim_keys if k in ro_params), None)
                    if dk is not None:
                        kw[dk] = int(token_dim)
                    self.readout = GraphReadout(**kw).to(device)

            elif len(ro_names) >= 2 and ro_names[0] == "node_types" and ro_names[1] in dim_keys:
                node_types_arg = example_graph.x_dict if hasattr(example_graph, 'x_dict') else {nt: None for nt in node_types}
                # --- Robust GraphReadout init (your repo requires node_types dict-like) ---
                import inspect
                ro_params = inspect.signature(GraphReadout.__init__).parameters
                ro_names = [n for n in ro_params.keys() if n != "self"]

                # Prefer dict of node types from hetero graph (works with .keys())
                node_types_arg = getattr(example_graph, "x_dict", None)
                if node_types_arg is None:
                    nts = meta[0] if isinstance(meta, (tuple, list)) else meta
                    node_types_arg = {nt: None for nt in nts}

                # Clean ro_kw to avoid duplicate hidden_dim / node_types
                ro_kw_clean = dict(ro_kw) if "ro_kw" in locals() else {}
                for k in ("node_types","hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels"):
                    ro_kw_clean.pop(k, None)

                dim_keys = ("hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels")

                # Decide positional order if signature exposes it
                if len(ro_names) >= 2 and ro_names[0] in dim_keys and ro_names[1] == "node_types":
                    self.readout = GraphReadout(int(token_dim), node_types_arg, **ro_kw_clean).to(device)
                elif len(ro_names) >= 2 and ro_names[0] == "node_types" and ro_names[1] in dim_keys:
                    self.readout = GraphReadout(node_types_arg, int(token_dim), **ro_kw_clean).to(device)
                else:
                    # Keyword fallback
                    kw = dict(ro_kw_clean)
                    if "node_types" in ro_params:
                        kw["node_types"] = node_types_arg
                    dk = next((k for k in dim_keys if k in ro_params), None)
                    if dk is not None:
                        kw[dk] = int(token_dim)
                    self.readout = GraphReadout(**kw).to(device)

            else:
                # fallback: keyword-based
                kw = dict(ro_kw)
                kw["node_types"] = node_types
                if dim_key is not None:
                    kw[dim_key] = int(token_dim)
                # --- Robust GraphReadout init (your repo requires node_types dict-like) ---
                import inspect
                ro_params = inspect.signature(GraphReadout.__init__).parameters
                ro_names = [n for n in ro_params.keys() if n != "self"]

                # Prefer dict of node types from hetero graph (works with .keys())
                node_types_arg = getattr(example_graph, "x_dict", None)
                if node_types_arg is None:
                    nts = meta[0] if isinstance(meta, (tuple, list)) else meta
                    node_types_arg = {nt: None for nt in nts}

                # Clean ro_kw to avoid duplicate hidden_dim / node_types
                ro_kw_clean = dict(ro_kw) if "ro_kw" in locals() else {}
                for k in ("node_types","hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels"):
                    ro_kw_clean.pop(k, None)

                dim_keys = ("hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels")

                # Decide positional order if signature exposes it
                if len(ro_names) >= 2 and ro_names[0] in dim_keys and ro_names[1] == "node_types":
                    self.readout = GraphReadout(int(token_dim), node_types_arg, **ro_kw_clean).to(device)
                elif len(ro_names) >= 2 and ro_names[0] == "node_types" and ro_names[1] in dim_keys:
                    self.readout = GraphReadout(node_types_arg, int(token_dim), **ro_kw_clean).to(device)
                else:
                    # Keyword fallback
                    kw = dict(ro_kw_clean)
                    if "node_types" in ro_params:
                        kw["node_types"] = node_types_arg
                    dk = next((k for k in dim_keys if k in ro_params), None)
                    if dk is not None:
                        kw[dk] = int(token_dim)
                    self.readout = GraphReadout(**kw).to(device)

            # --- Robust GraphReadout init (your repo requires node_types dict-like) ---
            import inspect
            ro_params = inspect.signature(GraphReadout.__init__).parameters
            ro_names = [n for n in ro_params.keys() if n != "self"]

            # Prefer dict of node types from hetero graph (works with .keys())
            node_types_arg = getattr(example_graph, "x_dict", None)
            if node_types_arg is None:
                nts = meta[0] if isinstance(meta, (tuple, list)) else meta
                node_types_arg = {nt: None for nt in nts}

            # Clean ro_kw to avoid duplicate hidden_dim / node_types
            ro_kw_clean = dict(ro_kw) if "ro_kw" in locals() else {}
            for k in ("node_types","hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels"):
                ro_kw_clean.pop(k, None)

            dim_keys = ("hidden_dim","hidden_channels","d_model","dim","channels","in_channels","out_channels")

            # Decide positional order if signature exposes it
            if len(ro_names) >= 2 and ro_names[0] in dim_keys and ro_names[1] == "node_types":
                self.readout = GraphReadout(int(token_dim), node_types_arg, **ro_kw_clean).to(device)
            elif len(ro_names) >= 2 and ro_names[0] == "node_types" and ro_names[1] in dim_keys:
                self.readout = GraphReadout(node_types_arg, int(token_dim), **ro_kw_clean).to(device)
            else:
                # Keyword fallback
                kw = dict(ro_kw_clean)
                if "node_types" in ro_params:
                    kw["node_types"] = node_types_arg
                dk = next((k for k in dim_keys if k in ro_params), None)
                if dk is not None:
                    kw[dk] = int(token_dim)
                self.readout = GraphReadout(**kw).to(device)

        # Classifier head
        if self.classifier is None:
            self.classifier = nn.Linear(int(token_dim), self.num_classes).to(device)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        x = batch["image"]
        device = x.device

        enc = self.encoder(x)
        tokens = self._get_tokens(enc)  # expect [B, N, D]

        if tokens.ndim != 3:
            raise RuntimeError(f"Expected tokens [B,N,D], got shape {tuple(tokens.shape)}")

        B, N, D = tokens.shape

        # anchor embeddings (project if needed)
        anchor_embs = self.anchor_embs_raw.to(device)
        if anchor_embs.ndim != 2:
            raise RuntimeError(f"Expected anchor_embs [M,D], got {tuple(anchor_embs.shape)}")

        if anchor_embs.shape[1] != D:
            if self.anchor_proj is None:
                self.anchor_proj = nn.Linear(anchor_embs.shape[1], D, bias=False).to(device)
            anchor_embs = self.anchor_proj(anchor_embs)

        # Build one graph first to initialize GNN/readout/head using metadata
        if self.graph_builder is None:
            # graph_builder created lazily in _ensure_graph_modules, but we need it to create example graph
            from retbridge.graph.builder import OCTGraphBuilder
            gb_sig = inspect.signature(OCTGraphBuilder.__init__).parameters
            gb_kwargs = {}
            if "d_model" in gb_sig:
                gb_kwargs["d_model"] = int(D)
            elif "hidden_dim" in gb_sig:
                gb_kwargs["hidden_dim"] = int(D)
            self.graph_builder = OCTGraphBuilder(**gb_kwargs)
            if hasattr(self.graph_builder, "proj"):
                try:
                    self.graph_builder.proj = nn.Identity()
                except Exception:
                    pass

        g0 = self.graph_builder(tokens[0], anchor_embs).to(device)
        self._ensure_graph_modules(token_dim=D, example_graph=g0, device=device)

        logits_list = []
        graphs = []
        oct_h_list = []

        for b in range(B):
            g = self.graph_builder(tokens[b], anchor_embs).to(device)
            h_dict = self.gnn(g.x_dict, g.edge_index_dict)
            oct_h_list.append(h_dict.get("oct", None))  # for NCE
            pooled = self.readout(h_dict)               # [1,D] or [D]
            if pooled.ndim == 1:
                pooled = pooled.unsqueeze(0)
            logits_list.append(self.classifier(pooled)) # [1,C]
            graphs.append(g)

        logits = torch.cat(logits_list, dim=0)          # [B,C]
        return {"logits": logits, "graphs": graphs, "oct_h": oct_h_list, "enc": enc}


def load_ckpt(path: str, device: torch.device) -> Dict[str, Any]:
    return torch.load(path, map_location=device)


@torch.no_grad()
def evaluate(model: nn.Module,
             loader: DataLoader,
             device: torch.device,
             num_classes: int,
             amp: bool) -> Dict[str, float]:
    model.eval()
    losses: List[float] = []
    correct = 0
    total = 0

    y_true: List[np.ndarray] = []
    y_prob: List[np.ndarray] = []

    autocast = torch.cuda.amp.autocast if torch.cuda.is_available() else torch.cpu.amp.autocast

    for x, y in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)

        with autocast(enabled=amp):
            logits = model({"image": x})["logits"]
            loss = F.cross_entropy(logits, y)

        losses.append(float(loss.item()))
        pred = logits.argmax(dim=1)
        correct += int((pred == y).sum().item())
        total += int(y.numel())

        prob = torch.softmax(logits, dim=1).detach().cpu().numpy()
        y_prob.append(prob)
        y_true.append(y.detach().cpu().numpy())

    val_loss = float(np.mean(losses)) if losses else float("nan")
    val_acc = float(correct / max(total, 1))

    macro_auroc = float("nan")
    if y_true and y_prob:
        yt = np.concatenate(y_true, axis=0).astype(int)
        yp = np.concatenate(y_prob, axis=0).astype(np.float32)

        aucs: List[float] = []
        for c in range(num_classes):
            y_bin = (yt == c).astype(int)
            if y_bin.min() == y_bin.max():
                continue
            try:
                aucs.append(roc_auc_score(y_bin, yp[:, c]))
            except Exception:
                pass
        if aucs:
            macro_auroc = float(np.mean(aucs))

    model.train()
    return {"val/loss": val_loss, "val/acc": val_acc, "val/macro_auroc": macro_auroc}


def materialize_lazy_modules_if_needed(model: nn.Module, loader: DataLoader, device: torch.device, amp: bool) -> None:
    """Graph model lazily creates GNN/readout on first forward; do a single forward before optimizer/load."""
    model.eval()
    autocast = torch.cuda.amp.autocast if torch.cuda.is_available() else torch.cpu.amp.autocast
    with torch.no_grad():
        x, _ = next(iter(loader))
        x = x.to(device)
        with autocast(enabled=amp):
            _ = model({"image": x})
    model.train()


def main():
    p = argparse.ArgumentParser("Train OCT2017 encoder-only / graph-only / retbridge (lambda_nce switch)")

    # data / io
    p.add_argument("--data_root", type=str, required=True,
                   help="OCT2017 root containing train/ (and optionally val/, test/).")
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--run_dir", type=str, default="")
    p.add_argument("--resume_from", type=str, default="", help="Path to last.pt or step_latest.pt")

    # switches (same idea as ODIR/APTOS)
    p.add_argument("--encoder_only", action="store_true",
                   help="Encoder-only baseline. If not set => graph model.")
    p.add_argument("--lambda_nce", type=float, default=0.1,
                   help="0.0 => graph-only baseline; >0 => retbridge-style (adds InfoNCE).")

    # encoder-only (torchvision) flags
    p.add_argument("--arch", type=str, default="resnet50",
                   choices=["resnet18", "resnet50", "efficientnet_b0"])
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--finetune_encoder", action="store_true")

    # training
    p.add_argument("--img_size", type=int, default=224)
    p.add_argument("--augment", action="store_true")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--amp", action="store_true")

    # split
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--splitseed", type=int, default=42)

    # checkpointing
    p.add_argument("--save_every_steps", type=int, default=0, help="Overwrite step_latest.pt every N steps.")
    p.add_argument("--keep_every_steps", type=int, default=0, help="Also keep step_<global>.pt every N steps.")

    # logging
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="retbridge-oct")
    p.add_argument("--wandb_entity", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_resume", action="store_true")

    p.add_argument("--torch_home", type=str, default="",
                   help="Where to cache torchvision pretrained weights (Drive-friendly).")

    args = p.parse_args()

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device:", device, flush=True)

    if args.use_wandb and not _WANDB_AVAILABLE:
        raise RuntimeError("wandb not installed. Run: pip install wandb")

    data_root = Path(args.data_root)
    train_dir = data_root / "train"
    val_dir = data_root / "val"

    if not train_dir.exists():
        raise RuntimeError(f"Missing train folder: {train_dir}")

    # persistent torchvision cache (helps Colab)
    project_root = Path(__file__).resolve().parents[2]
    default_torch_home = project_root / "pretrained" / "torch"
    torch_home = Path(args.torch_home) if args.torch_home.strip() else default_torch_home
    torch_home.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(torch_home)

    os.makedirs(args.out_dir, exist_ok=True)
    if args.run_dir:
        run_dir = Path(args.run_dir)
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        mode = "encoder_only" if args.encoder_only else ("graph_only" if args.lambda_nce <= 0 else f"retbridge_lambdaNCE{args.lambda_nce}")
        run_dir = Path(args.out_dir) / f"oct_{mode}_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # transforms
    to_rgb = True if args.encoder_only else False  # graph model uses Mirage (1ch ok)
    tfm_train = build_transforms(args.img_size, augment=args.augment, to_rgb=to_rgb)
    tfm_eval = build_transforms(args.img_size, augment=False, to_rgb=to_rgb)

    base_train = datasets.ImageFolder(str(train_dir), transform=tfm_train)
    class_to_idx = base_train.class_to_idx
    idx_to_class = {v: k for k, v in class_to_idx.items()}
    num_classes = len(idx_to_class)

    # val set
    if val_dir.exists():
        base_val = datasets.ImageFolder(str(val_dir), transform=tfm_eval)
        train_ds = base_train
        val_ds = base_val
        split_mode = "folder_val"
    else:
        y = np.array([t for _, t in base_train.samples], dtype=int)
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.val_ratio, random_state=args.splitseed)
        tr_idx, va_idx = next(sss.split(np.zeros(len(y)), y))

        train_ds = Subset(base_train, tr_idx.tolist())
        base_train_for_val = datasets.ImageFolder(str(train_dir), transform=tfm_eval)
        val_ds = Subset(base_train_for_val, va_idx.tolist())
        split_mode = "stratified_split"

        with open(run_dir / "split_indices.json", "w") as f:
            json.dump({"train_idx": tr_idx.tolist(), "val_idx": va_idx.tolist()}, f)

    # save metadata
    with open(run_dir / "classes.json", "w") as f:
        json.dump({"class_to_idx": class_to_idx, "idx_to_class": idx_to_class}, f, indent=2)
    with open(run_dir / "config.json", "w") as f:
        json.dump(vars(args), f, indent=2)

    print("[INFO] classes:", idx_to_class, flush=True)
    print("[INFO] split_mode:", split_mode, flush=True)
    print("[INFO] train size:", len(train_ds), "val size:", len(val_ds), flush=True)

    pin_memory = torch.cuda.is_available()
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=(args.num_workers > 0),
    )

    # model
    if args.encoder_only:
        m = build_torchvision_classifier(args.arch, num_classes, args.pretrained, args.finetune_encoder)
        model: nn.Module = TorchvisionClassifierWrapper(m).to(device)
    else:
        model = RETBridgeOCTGraphModel(num_classes=num_classes, finetune_encoder=args.finetune_encoder).to(device)
        materialize_lazy_modules_if_needed(model, train_loader, device, amp=args.amp)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    # wandb
    wandb_run = None
    wandb_id_path = run_dir / "wandb_id.txt"
    if args.use_wandb:
        run_name = args.wandb_run_name or run_dir.name
        wandb_id = None
        if args.wandb_resume and wandb_id_path.exists():
            wandb_id = wandb_id_path.read_text().strip()

        try:
            wandb_run = wandb.init(
                project=args.wandb_project,
                entity=args.wandb_entity or None,
                name=run_name,
                id=wandb_id,
                resume="allow" if args.wandb_resume else None,
                config={**vars(args), "split_mode": split_mode, "run_dir": str(run_dir)},
                dir=str(run_dir),
            )
            if wandb_run is not None:
                wandb_id_path.write_text(wandb_run.id)
        except Exception as e:
            print(f"[WARN] wandb.init failed ({type(e).__name__}): {e}", flush=True)
            print("[WARN] Continuing with W&B disabled for this run. Set --wandb_entity <team> or use --no_wandb.", flush=True)
            wandb_run = None

    # resume
    start_epoch = 1
    global_step = 0
    best_metric = -1.0

    last_ckpt = run_dir / "last.pt"
    best_ckpt = run_dir / "best.pt"
    step_latest = run_dir / "step_latest.pt"

    def save_ckpt(
        path,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        epoch: int,
        global_step: int,
        best_metric: float,
        is_epoch_end: bool = True,
    ) -> None:
        """
        Save a training checkpoint (atomic write to avoid partial files).
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        state = {
            "epoch": int(epoch),
            "global_step": int(global_step),
            "best_metric": float(best_metric),
            "is_epoch_end": bool(is_epoch_end),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": None,
        }

        if torch.cuda.is_available():
            try:
                state["cuda_rng_state_all"] = torch.cuda.get_rng_state_all()
            except Exception:
                state["cuda_rng_state_all"] = None

        tmp_path = path.with_suffix(path.suffix + ".tmp")
        torch.save(state, tmp_path)
        os.replace(tmp_path, path)


    if args.resume_from:
        ck = load_ckpt(args.resume_from, device=torch.device("cpu"))

        if not args.encoder_only:
            materialize_lazy_modules_if_needed(model, train_loader, device, amp=args.amp)

        model.load_state_dict(ck["model_state_dict"], strict=True)
        optimizer.load_state_dict(ck["optimizer_state_dict"])

        if "rng_state" in ck:
            torch.set_rng_state(ck["rng_state"])
        if torch.cuda.is_available() and ck.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng_state_all"])

        prev_epoch = int(ck.get("epoch", 0))
        is_epoch_end = bool(ck.get("is_epoch_end", True))
        start_epoch = prev_epoch + (1 if is_epoch_end else 0)
        global_step = int(ck.get("global_step", 0))
        best_metric = float(ck.get("best_metric", best_metric))

        print("[INFO] resumed from:", args.resume_from, flush=True)
        print("[INFO] start_epoch:", start_epoch, "global_step:", global_step, "best_metric:", best_metric, flush=True)

    # AMP
    scaler = torch.cuda.amp.GradScaler(enabled=(args.amp and torch.cuda.is_available()))
    autocast = torch.cuda.amp.autocast if torch.cuda.is_available() else torch.cpu.amp.autocast

    # optional NCE
    info_nce_node_anchor = None
    if (not args.encoder_only) and (args.lambda_nce > 0):
        from retbridge.losses.contrastive_and_anchor import info_nce_node_anchor as _nce
        info_nce_node_anchor = _nce

    print("[INFO] Starting training...", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_cls = 0.0
        total_nce = 0.0
        correct = 0
        total = 0

        t0 = time.time()
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with autocast(enabled=scaler.is_enabled()):
                out = model({"image": x})
                logits = out["logits"]
                l_cls = F.cross_entropy(logits, y)

                l_nce = torch.tensor(0.0, device=device)
                if info_nce_node_anchor is not None:
                    terms = []
                    # post-GNN oct node embeddings => this actually influences trainable GNN weights
                    for h in out.get("oct_h", []):
                        if h is None:
                            continue
                        anchors = getattr(model, "anchor_embs", None)
                        if anchors is None:
                            anchors = getattr(model, "anchor_embs_raw")
                        terms.append(info_nce_node_anchor(h, anchors))
                    if terms:
                        l_nce = torch.stack(terms).mean()

                loss = l_cls + float(args.lambda_nce) * l_nce

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            bs = int(y.numel())
            total_loss += float(loss.item()) * bs
            total_cls += float(l_cls.item()) * bs
            total_nce += float(l_nce.item()) * bs
            total += bs

            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())

            global_step += 1

            if args.log_every > 0 and (global_step % args.log_every == 0):
              lr = optimizer.param_groups[0].get("lr", args.lr)
              print(
                  f"[step {global_step}] epoch={epoch} loss={total_loss/max(total,1):.4f} "
                  f"cls={total_cls/max(total,1):.4f} nce={total_nce/max(total,1):.4f} lr={lr}",
                  flush=True,
              )

            if wandb_run is not None and (global_step % 50 == 0):
                wandb_run.log(
                    {"train/step_loss": float(loss.item()),
                     "train/step_cls": float(l_cls.item()),
                     "train/step_nce": float(l_nce.item())},
                    step=global_step,
                )

            if args.save_every_steps and (global_step % args.save_every_steps == 0):
                save_ckpt(str(step_latest), model, optimizer, epoch, global_step, best_metric, is_epoch_end=False)
                if args.keep_every_steps and (global_step % args.keep_every_steps == 0):
                    keep_path = run_dir / f"step_{global_step}.pt"
                    save_ckpt(str(keep_path), model, optimizer, epoch, global_step, best_metric, is_epoch_end=False)

        epoch_time = time.time() - t0
        train_loss = total_loss / max(total, 1)
        train_acc = float(correct / max(total, 1))

        print(f"[OCT] epoch={epoch} train/loss={train_loss:.6f} train/acc={train_acc:.4f} time={epoch_time/60:.1f}m", flush=True)

        if wandb_run is not None:
            wandb_run.log(
                {"train/epoch_loss": train_loss,
                 "train/epoch_acc": train_acc,
                 "train/epoch_cls": total_cls / max(total, 1),
                 "train/epoch_nce": total_nce / max(total, 1),
                 "epoch_time_min": epoch_time / 60.0},
                step=global_step,
            )

        # val
        val_metrics = evaluate(model, val_loader, device, num_classes=num_classes, amp=args.amp)
        print(val_metrics, flush=True)
        if wandb_run is not None:
            wandb_run.log(val_metrics, step=global_step)

        # last
        save_ckpt(str(last_ckpt), model, optimizer, epoch, global_step, best_metric, is_epoch_end=True)

        # best
        score = val_metrics.get("val/macro_auroc", float("nan"))
        if not (score == score):  # NaN
            score = val_metrics.get("val/acc", float("nan"))

        if score == score and float(score) > best_metric:
            best_metric = float(score)
            save_ckpt(str(best_ckpt), model, optimizer, epoch, global_step, best_metric, is_epoch_end=True)
            print(f"  -> saved best.pt (best_metric={best_metric:.6f})", flush=True)

    if wandb_run is not None:
        wandb_run.finish()

    print("[INFO] done. run_dir:", str(run_dir), flush=True)
    print("[INFO] best.pt:", str(best_ckpt), flush=True)
    print("[INFO] last.pt:", str(last_ckpt), flush=True)


if __name__ == "__main__":
    main()