import os
from typing import Dict, Any, List

from PIL import Image
import torch
from torch.utils.data import Dataset


OCT2017_CLASSES: List[str] = ["CNV", "DME", "DRUSEN", "NORMAL"]
OCT2017_CLASS_TO_IDX: Dict[str, int] = {name: i for i, name in enumerate(OCT2017_CLASSES)}


class OCT2017Dataset(Dataset):
    """OCT2017 4-class OCT dataset.

    Directory structure:
      root/
        train/ CNV, DME, DRUSEN, NORMAL
        val/   ...
        test/  ...
    """

    def __init__(self, root: str, split: str, transform=None):
        super().__init__()
        assert split in {"train", "val", "test"}
        self.root = root
        self.split = split
        self.transform = transform

        split_dir = os.path.join(root, split)
        self.samples = []

        for class_name, class_idx in OCT2017_CLASS_TO_IDX.items():
            class_dir = os.path.join(split_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
            for fname in os.listdir(class_dir):
                if not fname.lower().endswith((".jpeg", ".jpg", ".png", ".tif", ".tiff")):
                    continue
                img_path = os.path.join(class_dir, fname)
                self.samples.append((img_path, class_idx))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("L")  # grayscale
        if self.transform is not None:
            img = self.transform(img)
        else:
            # minimal default: convert to 1-channel tensor
            img = torch.from_numpy(
                torch.ByteTensor(torch.ByteStorage.from_buffer(img.tobytes()))
                .view(img.size[1], img.size[0])
                .float()
            )[None] / 255.0

        return {
            "image": img,
            "label": torch.tensor(label, dtype=torch.long),
            "path": img_path,
        }
