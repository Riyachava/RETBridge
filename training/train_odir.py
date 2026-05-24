#!/usr/bin/env python3
import os
import sys
import argparse
import time
import random
import inspect
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

try:
    from torchvision import transforms
except Exception:
    transforms = None

try:
    import wandb
    _WANDB_AVAILABLE = True
except Exception:
    wandb = None
    _WANDB_AVAILABLE = False

from retbridge.models.ret_bridge_model import RETBridgeFundusModel
from retbridge.losses.contrastive_and_anchor import info_nce_node_anchor
from retbridge.datamodules.odir import ODIRDataset
from retbridge.models.encoder_only import EncoderOnlyFundusModel


LABEL_COLS_DEFAULT = ["N", "D", "G", "C", "A", "H", "M", "O"]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def filter_kwargs(callable_obj, kwargs: Dict[str, Any]) -> Dict[str, Any]:
    try:
        sig = inspect.signature(callable_obj)
        allowed = set(sig.parameters.keys())
        return {k: v for k, v in kwargs.items() if k in allowed}
    except Exception:
        return kwargs


def tensorize_batch(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if torch.is_tensor(v):
            out[k] = v.to(device)
        else:
            out[k] = v
    return out


def collate_fn(batch_list: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    images = torch.stack([b["image"] for b in batch_list], dim=0)
    labels = torch.stack([b["labels"] for b in batch_list], dim=0)
    out = {"image": images, "labels": labels}
    if "vessel_mask" in batch_list[0] and batch_list[0]["vessel_mask"] is not None:
        out["vessel_mask"] = torch.stack([b["vessel_mask"] for b in batch_list], dim=0)
    return out


class MultiLabelLoss(nn.Module):
    def __init__(self, pos_weight: Optional[torch.Tensor] = None):
        super().__init__()
        self.register_buffer("pos_weight", pos_weight if pos_weight is not None else None)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(logits, targets, pos_weight=self.pos_weight)


def compute_pos_weight_from_df(df: pd.DataFrame, label_cols: List[str]) -> Optional[torch.Tensor]:
    if not all(c in df.columns for c in label_cols):
        return None
    y = df[label_cols].values.astype(np.float32)
    pos = y.sum(axis=0)
    neg = y.shape[0] - pos
    pos = np.clip(pos, 1.0, None)
    pw = neg / pos
    pw = np.clip(pw, 1.0, 50.0).astype(np.float32)
    return torch.tensor(pw, dtype=torch.float32)


def materialize_lazy_modules(model: nn.Module, loader: DataLoader, device: torch.device) -> None:
    model.eval()
    with torch.no_grad():
        one = next(iter(loader))
        one = tensorize_batch(one, device)
        _ = model(one, vessel_mask=one.get("vessel_mask", None))
    model.train()


def save_checkpoint(
    path: str,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    global_step: int,
    best_metric: float,
) -> None:
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "is_epoch_end": True,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(ckpt, path)


def load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    return torch.load(path, map_location=device)


def evaluate_odir(model: nn.Module, val_loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()

    y_true_all = []
    y_prob_all = []
    losses = []

    with torch.no_grad():
        for batch in val_loader:
            batch = tensorize_batch(batch, device)
            out = model(batch, vessel_mask=batch.get("vessel_mask", None))

            logits = out["logits"]
            labels = batch["labels"]

            loss = F.binary_cross_entropy_with_logits(logits, labels)
            losses.append(float(loss.item()))

            prob = torch.sigmoid(logits).detach().cpu().numpy()
            y = labels.detach().cpu().numpy()

            y_prob_all.append(prob)
            y_true_all.append(y)

    y_true = np.concatenate(y_true_all, axis=0) if y_true_all else np.zeros((0, 8), dtype=np.float32)
    y_prob = np.concatenate(y_prob_all, axis=0) if y_prob_all else np.zeros((0, 8), dtype=np.float32)

    C = y_true.shape[1] if y_true.ndim == 2 and y_true.shape[0] > 0 else 0

    aucs = []
    aps = []
    for c in range(C):
        if y_true[:, c].min() == y_true[:, c].max():
            continue
        try:
            aucs.append(roc_auc_score(y_true[:, c], y_prob[:, c]))
        except Exception:
            pass
        try:
            aps.append(average_precision_score(y_true[:, c], y_prob[:, c]))
        except Exception:
            pass

    macro_auroc = float(np.mean(aucs)) if len(aucs) else float("nan")
    macro_ap = float(np.mean(aps)) if len(aps) else float("nan")

    macro_f1 = float("nan")
    micro_f1 = float("nan")
    if C > 0:
        ths = np.linspace(0.01, 0.5, 50)
        best_th = np.full(C, 0.5, dtype=np.float32)

        for c in range(C):
            if y_true[:, c].min() == y_true[:, c].max():
                continue
            best_f = -1.0
            best_t = 0.5
            for t in ths:
                pred = (y_prob[:, c] >= t).astype(int)
                f = f1_score(y_true[:, c], pred, zero_division=0)
                if f > best_f:
                    best_f = f
                    best_t = t
            best_th[c] = best_t

        y_pred = (y_prob >= best_th[None, :]).astype(int)
        macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        micro_f1 = float(f1_score(y_true, y_pred, average="micro", zero_division=0))

    val_loss = float(np.mean(losses)) if losses else float("nan")

    model.train()
    return {
        "val/loss": val_loss,
        "val/macro_auroc": macro_auroc,
        "val/macro_ap": macro_ap,
        "val/macro_f1_tuned": macro_f1,
        "val/micro_f1_tuned": micro_f1,
    }


def build_transforms(img_size: int):
    if transforms is None:
        raise RuntimeError("torchvision is required for transforms")
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
    ])


def main():
    p = argparse.ArgumentParser("Train RET-Bridge on ODIR-5K (patient-level val, logs AUROC/AP/F1)")
    p.add_argument("--csv", type=str, required=True)
    p.add_argument("--images", type=str, required=True)
    p.add_argument("--img_size", type=int, default=512)
    p.add_argument("--label_cols", type=str, default=",".join(LABEL_COLS_DEFAULT))
    p.add_argument("--val_ratio", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--splitseed", type=int, default=42)

    p.add_argument("--vessel_pred_dir", type=str, default="")
    p.add_argument("--strict_vessel", action="store_true")

    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--lambda_nce", type=float, default=0.1)
    p.add_argument("--use_pos_weight", action="store_true")
    p.add_argument("--encoder_only", action="store_true", help="Use encoder-only baseline (no graph, no anchors).")

    p.add_argument("--log_every", type=int, default=200, help="Print step metrics every N training steps.")

    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--run_dir", type=str, default="")
    p.add_argument("--resume_from", type=str, default="")

    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="retbridge-odir")
    p.add_argument("--wandb_entity", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_resume", action="store_true")

    args = p.parse_args()

    try:
        sys.stdout.reconfigure(line_buffering=True)
    except Exception:
        pass

    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[INFO] device:", device, flush=True)

    if args.use_wandb and not _WANDB_AVAILABLE:
        raise RuntimeError("wandb not installed. Run: pip install wandb")

    os.makedirs(args.out_dir, exist_ok=True)

    if args.run_dir:
        run_dir = args.run_dir
    else:
        stamp = time.strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(args.out_dir, f"odir_run_{stamp}")

    os.makedirs(run_dir, exist_ok=True)

    df = pd.read_csv(args.csv)
    if "ID" not in df.columns:
        raise RuntimeError("Expected column 'ID' in ODIR csv for patient-level split.")

    gss = GroupShuffleSplit(n_splits=1, test_size=args.val_ratio, random_state=args.splitseed)
    train_idx, val_idx = next(gss.split(df, groups=df["ID"].astype(str)))

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    train_csv = os.path.join(run_dir, "odir_train_patient.csv")
    val_csv = os.path.join(run_dir, "odir_val_patient.csv")
    train_df.to_csv(train_csv, index=False)
    val_df.to_csv(val_csv, index=False)

    overlap = len(set(train_df["ID"].astype(str)) & set(val_df["ID"].astype(str)))
    print("[INFO] train rows:", len(train_df), "val rows:", len(val_df), "ID overlap:", overlap, flush=True)

    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    pos_weight = None
    if args.use_pos_weight:
        pos_weight = compute_pos_weight_from_df(train_df, label_cols)
        if pos_weight is not None:
            print("[INFO] pos_weight:", pos_weight.tolist(), flush=True)
        else:
            print("[WARN] pos_weight requested but label cols not found in csv; continuing without pos_weight", flush=True)

    tfm = build_transforms(args.img_size)

    vessel_dir = args.vessel_pred_dir.strip() or None
    ds_kwargs = {
        "csv_path": train_csv,
        "image_root": args.images,
        "transform": tfm,
        "use_metadata": True,
        "vessel_pred_dir": vessel_dir,
        "strict_vessel": args.strict_vessel,
    }
    train_ds = ODIRDataset(**filter_kwargs(ODIRDataset, ds_kwargs))

    ds_kwargs_val = dict(ds_kwargs)
    ds_kwargs_val["csv_path"] = val_csv
    val_ds = ODIRDataset(**filter_kwargs(ODIRDataset, ds_kwargs_val))

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
    )

    if args.encoder_only:
        model = EncoderOnlyFundusModel(num_labels=len(label_cols), finetune_encoder=False).to(device)
    else:
        model = RETBridgeFundusModel(num_labels=len(label_cols)).to(device)

    materialize_lazy_modules(model, loader, device)
    model = model.to(device)

    cls_loss = MultiLabelLoss(pos_weight=pos_weight.to(device) if pos_weight is not None else None)

    optimizer = torch.optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    opt_params = sum(p.numel() for g in optimizer.param_groups for p in g["params"])
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("optimizer_matches_trainable:", opt_params == trainable_params, flush=True)
    print("optimizer_params:", opt_params, flush=True)
    print("trainable_params:", trainable_params, flush=True)

    wandb_run = None
    wandb_id_path = os.path.join(run_dir, "wandb_id.txt")
    if args.use_wandb:
        run_name = args.wandb_run_name or os.path.basename(run_dir)

        wandb_id = None
        if args.wandb_resume and os.path.exists(wandb_id_path):
            with open(wandb_id_path, "r") as f:
                wandb_id = f.read().strip()

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity or None,
            name=run_name,
            id=wandb_id,
            resume="allow" if args.wandb_resume else None,
            config={
                "csv": args.csv,
                "images": args.images,
                "batch_size": args.batch_size,
                "epochs": args.epochs,
                "lr": args.lr,
                "weight_decay": args.weight_decay,
                "lambda_nce": args.lambda_nce,
                "val_ratio": args.val_ratio,
                "seed": args.seed,
                "splitseed": args.splitseed,
                "vessel_pred_dir": args.vessel_pred_dir,
                "strict_vessel": args.strict_vessel,
                "use_pos_weight": args.use_pos_weight,
                "encoder_only": args.encoder_only,
                "log_every": args.log_every,
            },
        )
        with open(wandb_id_path, "w") as f:
            f.write(wandb_run.id)

    start_epoch = 1
    global_step = 0
    best_metric = -1.0

    last_ckpt = os.path.join(run_dir, "last.pt")
    best_ckpt = os.path.join(run_dir, "best.pt")

    if args.resume_from:
        ck = load_checkpoint(args.resume_from, device=torch.device("cpu"))
        model.load_state_dict(ck["model_state_dict"], strict=False)
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_epoch = int(ck.get("epoch", 0)) + 1
        global_step = int(ck.get("global_step", 0))
        best_metric = float(ck.get("best_metric", best_metric))
        print("[INFO] resumed from:", args.resume_from, flush=True)
        print("[INFO] start_epoch:", start_epoch, "global_step:", global_step, "best_metric:", best_metric, flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        n = 0

        for batch in loader:
            batch = tensorize_batch(batch, device)

            out = model(batch, vessel_mask=batch.get("vessel_mask", None))
            logits = out["logits"]
            labels = batch["labels"]

            l_cls = cls_loss(logits, labels)

            l_nce = torch.tensor(0.0, device=device)
            if (not args.encoder_only) and (args.lambda_nce > 0):
                nce_terms = []
                for g in out.get("graphs", []):
                    try:
                        if "lesion" in getattr(g, "node_types", []):
                            nce_terms.append(info_nce_node_anchor(g["lesion"].x, model.anchor_embs))
                    except Exception:
                        pass
                if nce_terms:
                    l_nce = torch.stack(nce_terms).mean()

            loss = l_cls + args.lambda_nce * l_nce

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            bs = logits.size(0)
            total_loss += float(loss.item()) * bs
            n += bs
            global_step += 1

            if args.log_every > 0 and (global_step % args.log_every == 0):
                lr = optimizer.param_groups[0].get("lr", args.lr)
                print(
                    f"[step {global_step}] epoch={epoch} loss={float(loss.item()):.4f} "
                    f"l_cls={float(l_cls.item()):.4f} l_nce={float(l_nce.item()):.4f} lr={lr}",
                    flush=True,
                )

            if wandb_run is not None and (global_step % 50 == 0):
                wandb_run.log(
                    {
                        "train/step_loss": float(loss.item()),
                        "train/step_l_cls": float(l_cls.item()),
                        "train/step_l_nce": float(l_nce.item()),
                    },
                    step=global_step,
                )

        avg_loss = total_loss / max(n, 1)
        print(f"[Epoch {epoch}/{args.epochs}] train/epoch_loss={avg_loss:.6f}", flush=True)

        if wandb_run is not None:
            wandb_run.log({"train/epoch_loss": avg_loss}, step=global_step)

        val_metrics = evaluate_odir(model, val_loader, device)
        print(val_metrics, flush=True)
        if wandb_run is not None:
            wandb_run.log(val_metrics, step=global_step)

        save_checkpoint(last_ckpt, model, optimizer, epoch, global_step, best_metric)

        score = val_metrics.get("val/macro_auroc", float("nan"))
        if score == score and score > best_metric:
            best_metric = float(score)
            save_checkpoint(best_ckpt, model, optimizer, epoch, global_step, best_metric)
            print(f"  -> saved best.pt (best_metric={best_metric:.6f})", flush=True)

    if wandb_run is not None:
        wandb_run.finish()

    print("[INFO] done. run_dir:", run_dir, flush=True)
    print("[INFO] best.pt:", best_ckpt, flush=True)
    print("[INFO] last.pt:", last_ckpt, flush=True)


if __name__ == "__main__":
    main()
