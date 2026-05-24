import os
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


ODIR_LABEL_COLUMNS: List[str] = ["N", "D", "G", "C", "A", "H", "M", "O"]
# N: Normal, D: Diabetes, G: Glaucoma, C: Cataract,
# A: Age-related Macular Degeneration, H: Hypertension,
# M: Myopia, O: Other abnormalities


@dataclass
class ODIRSample:
    sample_id: str
    image_path: str
    labels: torch.FloatTensor
    age: Optional[int]
    sex: Optional[str]
    side: str  # "left" or "right"


class ODIRDataset(Dataset):
    """ODIR-5K dataset in per-eye form.

    Expected CSV schema:
      ID, Patient Age, Patient Sex,
      Left-Fundus, Right-Fundus,
      Left-Diagnostic Keywords, Right-Diagnostic Keywords,
      N, D, G, C, A, H, M, O

    We use Left/Right-Fundus and the 8 label columns. Age/Sex are kept as metadata.
    """

    def __init__(
        self,
        csv_path: str,
        image_root: str,
        split_csv: Optional[str] = None,
        split_name: Optional[str] = None,
        transform=None,
        use_metadata: bool = True,
    ):
        super().__init__()
        self.image_root = image_root
        self.transform = transform
        self.use_metadata = use_metadata

        df = pd.read_csv(csv_path)

        allowed_ids = None
        if split_csv is not None and split_name is not None:
            split_df = pd.read_csv(split_csv)
            allowed_ids = set(
                split_df.loc[split_df["split"] == split_name, "sample_id"].astype(str)
            )

        self.samples: List[ODIRSample] = []
        for _, row in df.iterrows():
            patient_id = str(row["ID"])
            age = None
            if "Patient Age" in df.columns and not pd.isna(row["Patient Age"]):
                try:
                    age = int(row["Patient Age"])
                except Exception:
                    age = None
            sex = None
            if "Patient Sex" in df.columns and not pd.isna(row["Patient Sex"]):
                sex = str(row["Patient Sex"])

            labels = torch.tensor(
                [int(row[col]) for col in ODIR_LABEL_COLUMNS],
                dtype=torch.float32,
            )

            for side in ("Left", "Right"):
                img_col = f"{side}-Fundus"
                if img_col not in df.columns:
                    continue
                rel_path = row[img_col]
                if pd.isna(rel_path) or not isinstance(rel_path, str):
                    continue

                sample_id = f"{patient_id}_{side.lower()}"
                if allowed_ids is not None and sample_id not in allowed_ids:
                    continue

                image_path = os.path.join(image_root, rel_path)
                self.samples.append(
                    ODIRSample(
                        sample_id=sample_id,
                        image_path=image_path,
                        labels=labels.clone(),
                        age=age,
                        sex=sex,
                        side=side.lower(),
                    )
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        s = self.samples[idx]
        img = Image.open(s.image_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        out: Dict[str, Any] = {
            "image": img,              # Tensor [3,H,W]
            "labels": s.labels,        # Float [8]
            "sample_id": s.sample_id,
            "side": s.side,
        }
        if self.use_metadata:
            out["age"] = s.age
            out["sex"] = s.sex
        return out
