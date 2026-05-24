import argparse
import json
import os
import random
from datetime import datetime
from typing import Dict, Any, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
import torch.optim as optim
from tqdm.auto import tqdm

from retbridge.models.ret_bridge_model import RETBridgeFundusModel
from retbridge.losses.contrastive_and_anchor import info_nce_node_anchor
from retbridge.models.encoder_only import EncoderOnlyFundusModel


# Prefer using your codebase dataset if it exists
try:
    from retbridge.datamodules.aptos import APTOSDataset as CodebaseAPTOSDataset
    _HAS_CODEBASE_APTOS = True
except Exception:
    CodebaseAPTOSDataset = None
    _HAS_CODEBASE_APTOS = False

try:
    from torchvision import transforms
except ImportError:
    transforms = None

try:
    import wandb
    _WANDB_AVAILABLE = True
except ImportError:
    wandb = None
    _WANDB_AVAILABLE = False


# -------------------------
# Seed for reproducibility
# -------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------------
# Metrics
# -------------------------
def accuracy_from_logits(logits: torch.Tensor, y: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return float((preds == y).float().mean().item())


def quadratic_weighted_kappa(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 5) -> float:
    """
    QWK implementation without sklearn.
    """
    y_true = y_true.astype(int)
    y_pred = y_pred.astype(int)
    N = len(y_true)
    if N == 0:
        return 0.0

    O = np.zeros((num_classes, num_classes), dtype=np.float64)
    for a, b in zip(y_true, y_pred):
        if 0 <= a < num_classes and 0 <= b < num_classes:
            O[a, b] += 1.0

    act_hist = np.bincount(y_true, minlength=num_classes).astype(np.float64)
    pred_hist = np.bincount(y_pred, minlength=num_classes).astype(np.float64)
    E = np.outer(act_hist, pred_hist) / max(N, 1)

    W = np.zeros((num_classes, num_classes), dtype=np.float64)
    denom = (num_classes - 1) ** 2
    for i in range(num_classes):
        for j in range(num_classes):
            W[i, j] = ((i - j) ** 2) / denom

    num = (W * O).sum()
    den = (W * E).sum()
    if den == 0:
        return 0.0
    return float(1.0 - num / den)


# -------------------------
# Fallback dataset (robust)
# -------------------------
class SimpleAPTOSDataset(Dataset):
    """
    Fallback dataset if your codebase APTOSDataset signature doesn't match.
    Expects master_csv with at least:
      - id_code (preferred) OR image_path
      - diagnosis (preferred) OR label/dr_grade
    Optional split_csv with columns: id_code, split (train/val/test)
    """
    def __init__(
        self,
        master_csv: str,
        image_root: str,
        split_csv: Optional[str],
        split_name: str,
        transform=None,
    ):
        import pandas as pd

        df = pd.read_csv(master_csv)

        # label column
        label_col = None
        for c in ["diagnosis", "label", "dr_grade", "grade"]:
            if c in df.columns:
                label_col = c
                break
        if label_col is None:
            raise ValueError(f"Could not find label column in {master_csv}. Columns: {list(df.columns)}")

        # image path column
        if "image_path" in df.columns:
            df["__img_path__"] = df["image_path"].astype(str)
        elif "filepath" in df.columns:
            df["__img_path__"] = df["filepath"].astype(str)
        elif "path" in df.columns:
            df["__img_path__"] = df["path"].astype(str)
        elif "id_code" in df.columns:
            # Kaggle APTOS uses .png in train_images
            df["__img_path__"] = df["id_code"].astype(str).apply(lambda x: os.path.join(image_root, f"{x}.png"))
        else:
            raise ValueError(f"Could not infer image path from {master_csv}. Need image_path or id_code.")

        # apply split if provided
        if split_csv is not None and os.path.exists(split_csv):
            split_df = pd.read_csv(split_csv)
            if "id_code" not in split_df.columns or "split" not in split_df.columns:
                raise ValueError("split_csv must contain columns: id_code, split")
            df = df.merge(split_df[["id_code", "split"]], on="id_code", how="inner")
            df = df[df["split"] == split_name].reset_index(drop=True)

        self.paths = df["__img_path__"].tolist()
        self.labels = df[label_col].astype(int).tolist()

        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx: int):
        from PIL import Image
        img = Image.open(self.paths[idx]).convert("RGB")
        x = self.transform(img) if self.transform is not None else img
        y = int(self.labels[idx])
        return {"image": x, "label": y, "path": self.paths[idx]}


def make_datasets(
    master_csv: str,
    split_csv: str,
    image_root: str,
    transform,
) -> Tuple[Dataset, Optional[Dataset]]:
    """
    Prefer using your repo's APTOSDataset; fall back if needed.
    Returns train_ds, val_ds(optional).
    """
    if _HAS_CODEBASE_APTOS:
        # Try the "expected" signature first.
        try:
            train_ds = CodebaseAPTOSDataset(
                csv_path=master_csv,
                image_root=image_root,
                split_csv=split_csv,
                split_name="train",
                transform=transform,
            )
            val_ds = CodebaseAPTOSDataset(
                csv_path=master_csv,
                image_root=image_root,
                split_csv=split_csv,
                split_name="val",
                transform=transform,
            )
            return train_ds, val_ds
        except TypeError:
            # Signature mismatch -> fallback
            pass
        except Exception:
            # Any other dataset internal error -> fallback
            pass

    # Fallback dataset
    train_ds = SimpleAPTOSDataset(master_csv, image_root, split_csv, "train", transform)
    val_ds = SimpleAPTOSDataset(master_csv, image_root, split_csv, "val", transform)
    return train_ds, val_ds


def collate_fn(batch_list):
    """
    Robust collate: allow dataset items to return:
      - label as int OR Tensor
      - label key name label/diagnosis/labels
    """
    images = torch.stack([b["image"] for b in batch_list], dim=0)

    # label key
    lab_key = "label"
    if lab_key not in batch_list[0]:
        for k in ["diagnosis", "labels", "target"]:
            if k in batch_list[0]:
                lab_key = k
                break

    labels = []
    for b in batch_list:
        y = b[lab_key]
        if isinstance(y, torch.Tensor):
            y = int(y.item())
        labels.append(y)

    labels = torch.tensor(labels, dtype=torch.long)
    return {"image": images, "label": labels}


def save_ckpt(path: str,
              model: torch.nn.Module,
              optimizer: torch.optim.Optimizer,
              epoch: int,
              global_step: int,
              best_metric: float,
              is_epoch_end: bool):
    ckpt = {
        "epoch": epoch,
        "global_step": global_step,
        "best_metric": best_metric,
        "is_epoch_end": is_epoch_end,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    torch.save(ckpt, path)


@torch.no_grad()
def eval_one_epoch(model, loader, device, ce_loss, lambda_nce: float, num_classes: int, args):
    model.eval()
    total_loss = 0.0
    n = 0

    y_true = []
    y_pred = []

    for batch in loader:
        batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}
        out: Dict[str, Any] = model({"image": batch["image"]}, vessel_mask=batch.get("vessel_mask", None))
        logits = out["logits"]
        labels = batch["label"]

        l_cls = ce_loss(logits, labels)

        # optional nce term (kept for symmetry)
        l_nce = torch.tensor(0.0, device=device)
        if (not args.encoder_only) and (args.lambda_nce > 0):
            nce_terms = []
            for g in out.get("graphs", []):
                if "lesion" in getattr(g, "node_types", []):
                    nce_terms.append(info_nce_node_anchor(g["lesion"].x, model.anchor_embs))
            if nce_terms:
                l_nce = torch.stack(nce_terms).mean()

        loss = l_cls + args.lambda_nce * l_nce

        bs = logits.size(0)
        total_loss += float(loss.item()) * bs
        n += bs

        preds = logits.argmax(dim=1).detach().cpu().numpy()
        y_true.append(labels.detach().cpu().numpy())
        y_pred.append(preds)

    y_true = np.concatenate(y_true) if y_true else np.array([])
    y_pred = np.concatenate(y_pred) if y_pred else np.array([])

    acc = float((y_true == y_pred).mean()) if y_true.size else 0.0
    qwk = quadratic_weighted_kappa(y_true, y_pred, num_classes=num_classes) if y_true.size else 0.0
    avg_loss = total_loss / max(n, 1)
    return avg_loss, acc, qwk


def main():
    p = argparse.ArgumentParser("Train RET-Bridge on APTOS-2019 (similar to ODIR trainer)")

    # data
    p.add_argument("--master_csv", type=str, required=True, help="Preprocessed aptos_master.csv")
    p.add_argument("--split_csv", type=str, required=True, help="aptos_split.csv (train/val split)")
    p.add_argument("--image_root", type=str, required=True, help="Folder with APTOS train_images/")
    p.add_argument("--num_classes", type=int, default=5)

    # training
    p.add_argument("--encoder_only", action="store_true", help="Use encoder-only baseline (no graph, no anchors).")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lambda_nce", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=13, help="Random seed for reproducibility")
    p.add_argument("--splitseed", type=int, default=42)

    # checkpointing / resume
    p.add_argument("--out_dir", type=str, required=True, help="Drive folder to store runs")
    p.add_argument("--run_dir", type=str, default="", help="Exact run directory to continue (resume)")
    p.add_argument("--resume_from", type=str, default="", help="Path to last.pt to resume from")
    p.add_argument("--save_every_steps", type=int, default=0, help="Optional step_latest.pt every N steps")

    # logging
    p.add_argument("--log_every", type=int, default=50)

    # wandb
    p.add_argument("--use_wandb", action="store_true")
    p.add_argument("--wandb_project", type=str, default="retbridge-aptos")
    p.add_argument("--wandb_entity", type=str, default="")
    p.add_argument("--wandb_run_name", type=str, default="")
    p.add_argument("--wandb_resume", action="store_true")

    args = p.parse_args()

    # Set seed for reproducibility
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # run dir
    os.makedirs(args.out_dir, exist_ok=True)
    if args.run_dir:
        run_dir = args.run_dir
        os.makedirs(run_dir, exist_ok=True)
        run_name = os.path.basename(run_dir.rstrip("/"))
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_name = args.wandb_run_name or f"aptos_retbridge_{ts}"
        run_dir = os.path.join(args.out_dir, run_name)
        os.makedirs(run_dir, exist_ok=True)

    print("[INFO] Run dir:", run_dir)

    # save config
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    # transforms
    if transforms is not None:
        tfm = transforms.Compose([
            transforms.Resize((512, 512)),
            transforms.ToTensor(),
        ])
    else:
        tfm = None

    # datasets / loaders
    train_ds, val_ds = make_datasets(args.master_csv, args.split_csv, args.image_root, tfm)

    train_loader = DataLoader(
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
    ) if val_ds is not None else None

    # model / loss / opt
    if args.encoder_only:
        model = EncoderOnlyFundusModel(num_labels=args.num_classes, finetune_encoder=False).to(device)
    else:
        model = RETBridgeFundusModel(num_labels=args.num_classes).to(device)
    model.eval()
    with torch.no_grad():
        one = next(iter(train_loader))
        one = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in one.items()}
        vmask = one.get("vessel_mask", None)
        _ = model({"image": one["image"]}, vessel_mask=vmask)
    model.train()
    model = model.to(device)
    ce_loss = torch.nn.CrossEntropyLoss()
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=1e-4,
    )

    # W&B
    wandb_run = None
    wandb_id_path = os.path.join(run_dir, "wandb_id.txt")
    if args.use_wandb:
        if not _WANDB_AVAILABLE:
            raise RuntimeError("wandb not installed. Run: pip install wandb")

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
            config=vars(args),
            dir=run_dir,
        )
        with open(wandb_id_path, "w") as f:
            f.write(wandb_run.id)

    # resume
    start_epoch = 1
    global_step = 0
    best_metric = -1e9  # best val_qwk (higher is better)

    last_path = os.path.join(run_dir, "last.pt")
    best_path = os.path.join(run_dir, "best.pt")
    step_path = os.path.join(run_dir, "step_latest.pt")

    if args.resume_from:
        ckpt = torch.load(args.resume_from, map_location=device)
        print("[INFO] Resuming from:", args.resume_from)

        # materialize lazy GNN/readout before strict load
        model.eval()
        with torch.no_grad():
            one = next(iter(train_loader))
            one = {k: v.to(device) for k, v in one.items()}
            _ = model({"image": one["image"]}, vessel_mask=batch.get("vessel_mask", None))

        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = int(ckpt["epoch"]) + (1 if ckpt.get("is_epoch_end", True) else 0)
        global_step = int(ckpt.get("global_step", 0))
        best_metric = float(ckpt.get("best_metric", best_metric))

        if ckpt.get("rng_state") is not None:
            torch.set_rng_state(ckpt["rng_state"])
        if torch.cuda.is_available() and ckpt.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state_all"])

        print(f"[INFO] start_epoch={start_epoch}, global_step={global_step}, best_metric={best_metric:.4f}")

    # training loop
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_acc = 0.0
        n = 0

        pbar = tqdm(train_loader, desc=f"APTOS epoch {epoch}/{args.epochs}", leave=False)

        for batch in pbar:
            global_step += 1
            batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

            out: Dict[str, Any] = model({"image": batch["image"]}, vessel_mask=batch.get("vessel_mask", None))
            logits = out["logits"]
            labels = batch["label"]

            l_cls = ce_loss(logits, labels)

            # optional NCE
            l_nce = torch.tensor(0.0, device=device)
            if (not args.encoder_only) and (args.lambda_nce > 0):
                nce_terms = []
                for g in out.get("graphs", []):
                    if "lesion" in getattr(g, "node_types", []):
                        nce_terms.append(info_nce_node_anchor(g["lesion"].x, model.anchor_embs))
                if nce_terms:
                    l_nce = torch.stack(nce_terms).mean()

            loss = l_cls + args.lambda_nce * l_nce

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            bs = logits.size(0)
            total_loss += float(loss.item()) * bs
            total_acc += accuracy_from_logits(logits, labels) * bs
            n += bs

            pbar.set_postfix(loss=float(loss.item()), L_cls=float(l_cls.item()), L_nce=float(l_nce.item()))

            if wandb_run is not None and (global_step % args.log_every == 0):
                wandb.log({
                    "train/step_loss": float(loss.item()),
                    "train/step_L_cls": float(l_cls.item()),
                    "train/step_L_nce": float(l_nce.item()),
                    "train/epoch": epoch,
                    "train/global_step": global_step,
                    "train/lr": optimizer.param_groups[0]["lr"],
                })

            if args.save_every_steps > 0 and (global_step % args.save_every_steps == 0):
                save_ckpt(step_path, model, optimizer, epoch, global_step, best_metric, is_epoch_end=False)

        train_loss = total_loss / max(n, 1)
        train_acc = total_acc / max(n, 1)
        print(f"[APTOS] epoch={epoch} train_loss={train_loss:.4f} train_acc={train_acc:.3f}")

        # validation
        if val_loader is not None:
            val_loss, val_acc, val_qwk = eval_one_epoch(
                model, val_loader, device, ce_loss, num_classes=args.num_classes, args=args, lambda_nce=args.lambda_nce,
            )
            print(f"[APTOS] epoch={epoch} val_loss={val_loss:.4f} val_acc={val_acc:.3f} val_qwk={val_qwk:.4f}")

            if wandb_run is not None:
                wandb.log({
                    "val/loss": val_loss,
                    "val/acc": val_acc,
                    "val/qwk": val_qwk,
                    "train/epoch_loss": train_loss,
                    "train/epoch_acc": train_acc,
                    "train/epoch": epoch,
                })

            # save best by QWK (paper-standard for APTOS)
            if val_qwk > best_metric:
                best_metric = val_qwk
                save_ckpt(best_path, model, optimizer, epoch, global_step, best_metric, is_epoch_end=True)
                print(f"  -> new BEST saved to {best_path} (best_val_qwk={best_metric:.4f})")
        else:
            if wandb_run is not None:
                wandb.log({"train/epoch_loss": train_loss, "train/epoch_acc": train_acc, "train/epoch": epoch})

        # always save last
        save_ckpt(last_path, model, optimizer, epoch, global_step, best_metric, is_epoch_end=True)

    if wandb_run is not None:
        wandb_run.finish()

    print("[INFO] Done. Run dir:", run_dir)
    print("[INFO] last:", last_path)
    print("[INFO] best:", best_path)


if __name__ == "__main__":
    main()
