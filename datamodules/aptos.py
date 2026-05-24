import os
from typing import Optional, Dict, Any

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset


APTOS_NUM_CLASSES = 5  # DR grades 0..4


class APTOSDataset(Dataset):
    """APTOS-2019 DR grading dataset.

    Expected CSV schema:
      id_code: str
      diagnosis: int in {0..4}

    We map id_code -> <image_root>/<id_code><image_ext>.
    """

    def __init__(
        self,
        csv_path: str,
        image_root: str,
        split_csv: Optional[str] = None,
        split_name: Optional[str] = None,
        image_ext: str = ".png",
        transform=None,
    ):
        super().__init__()
        self.image_root = image_root
        self.image_ext = image_ext
        self.transform = transform

        df = pd.read_csv(csv_path)

        allowed_ids = None
        if split_csv is not None and split_name is not None:
            split_df = pd.read_csv(split_csv)
            allowed_ids = set(
                split_df.loc[split_df["split"] == split_name, "id_code"].astype(str)
            )

        self.samples = []
        for _, row in df.iterrows():
            img_id = str(row["id_code"])
            if allowed_ids is not None and img_id not in allowed_ids:
                continue
            diagnosis = int(row["diagnosis"])
            assert 0 <= diagnosis < APTOS_NUM_CLASSES
            img_path = os.path.join(self.image_root, img_id + self.image_ext)
            self.samples.append((img_id, img_path, diagnosis))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_id, img_path, diagnosis = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)

        return {
            "image": img,
            "label": torch.tensor(diagnosis, dtype=torch.long),
            "id_code": img_id,
        }
