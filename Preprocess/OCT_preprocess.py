# ==============================
# OCT-2017 PREPROCESSING CELL
# =============================
import os
import pandas as pd

# ---------- PATHS (EDIT IF NEEDED) ----------
DRIVE_ROOT   = "/content/drive/MyDrive"
OCT_RAW_ROOT = os.path.join(DRIVE_ROOT, "OCT-2017", "OCT2017")
PREP_ROOT    = os.path.join(DRIVE_ROOT, "retbridge_preprocessed")
os.makedirs(PREP_ROOT, exist_ok=True)

OCT_PREP_DIR = os.path.join(PREP_ROOT, "oct2017")
os.makedirs(OCT_PREP_DIR, exist_ok=True)

print("OCT raw root:", OCT_RAW_ROOT)
assert os.path.isdir(OCT_RAW_ROOT), f"Missing: {OCT_RAW_ROOT}"

# ---------- 1) Scan train/val/test/class folders ----------
splits = ["train", "val", "test"]
classes = ["CNV", "DME", "DRUSEN", "NORMAL"]

rows = []
for split in splits:
    split_dir = os.path.join(OCT_RAW_ROOT, split)
    if not os.path.isdir(split_dir):
        print(f"WARNING: split dir not found: {split_dir} (skipping)")
        continue

    for cname in classes:
        class_dir = os.path.join(split_dir, cname)
        if not os.path.isdir(class_dir):
            print(f"WARNING: class dir not found: {class_dir} (skipping)")
            continue

        for fname in os.listdir(class_dir):
            if not fname.lower().endswith((".jpeg", ".jpg", ".png", ".tif", ".tiff")):
                continue
            abs_path = os.path.join(class_dir, fname)
            rel_path = os.path.relpath(abs_path, OCT_RAW_ROOT)
            rows.append(
                {
                    "split": split,
                    "class_name": cname,
                    "rel_path": rel_path,
                    "abs_path": abs_path,
                }
            )

oct_index_df = pd.DataFrame(rows).sort_values(["split", "class_name", "rel_path"])
print("OCT index shape:", oct_index_df.shape)
display(oct_index_df.head())

# ---------- 2) Save to Drive ----------
oct_index_csv = os.path.join(OCT_PREP_DIR, "oct2017_index.csv")
oct_index_df.to_csv(oct_index_csv, index=False)
print("Saved OCT index CSV ->", oct_index_csv)
print(oct_index_df["split"].value_counts())
