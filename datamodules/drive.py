import os
from typing import Dict, Any, Optional

from PIL import Image
import numpy as np
import torch
from torch.utils.data import Dataset


class DRIVEDataset(Dataset):
    """DRIVE retinal vessel segmentation dataset.

    Expected structure:
      root/training/images, root/training/1st_manual, root/training/mask
      root/test/images,     root/test/1st_manual,    root/test/mask
    """

    def __init__(
        self,
        root: str,
        split: str,
        transform_image=None,
        transform_mask=None,
        use_fov_mask: bool = True,
    ):
        super().__init__()
        assert split in {"train", "test"}
        subdir = "training" if split == "train" else "test"
        self.img_dir = os.path.join(root, subdir, "images")
        self.lab_dir = os.path.join(root, subdir, "1st_manual")
        self.fov_dir = os.path.join(root, subdir, "mask")
        self.transform_image = transform_image
        self.transform_mask = transform_mask
        self.use_fov_mask = use_fov_mask

        self.samples = []
        for fname in sorted(os.listdir(self.img_dir)):
            if not fname.lower().endswith((".tif", ".tiff", ".png", ".jpg", ".jpeg")):
                continue
            stem = os.path.splitext(fname)[0]
            img_path = os.path.join(self.img_dir, fname)

            # attempt typical manual label names
            candidate_names = [
                stem + "_manual1.tif",
                stem + "_manual1.gif",
                stem + ".gif",
                stem + ".tif",
            ]
            lab_path = None
            for cand in candidate_names:
                cp = os.path.join(self.lab_dir, cand)
                if os.path.exists(cp):
                    lab_path = cp
                    break
            if lab_path is None:
                raise FileNotFoundError(f"No vessel label found for {fname} in {self.lab_dir}")

            fov_path: Optional[str] = None
            if self.use_fov_mask and os.path.isdir(self.fov_dir):
                # typical FOV mask naming: <stem>_mask.gif
                fov_cand = os.path.join(self.fov_dir, stem + "_mask.gif")
                if os.path.exists(fov_cand):
                    fov_path = fov_cand

            self.samples.append((img_path, lab_path, fov_path))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path, lab_path, fov_path = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        lab = Image.open(lab_path).convert("L")

        if self.transform_image is not None:
            img = self.transform_image(img)
        else:
            img = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0

        if self.transform_mask is not None:
            lab_t = self.transform_mask(lab)
        else:
            lab_t = torch.from_numpy((np.array(lab) > 0).astype("float32"))[None]

        sample: Dict[str, Any] = {
            "image": img,
            "vessel_mask": lab_t,
            "image_path": img_path,
        }

        if self.use_fov_mask and fov_path is not None:
            fov = Image.open(fov_path).convert("L")
            if self.transform_mask is not None:
                fov_t = self.transform_mask(fov)
            else:
                fov_t = torch.from_numpy((np.array(fov) > 0).astype("float32"))[None]
            sample["fov_mask"] = fov_t

        return sample
