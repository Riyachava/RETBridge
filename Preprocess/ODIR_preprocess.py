import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------- PATHS (EDIT THESE IF NEEDED) ----------
DRIVE_ROOT    = "/content/drive/MyDrive"
ODIR_RAW_ROOT = os.path.join(DRIVE_ROOT, "ODIR-5K")   # contains the xlsx + Training_Images/
PREP_ROOT     = os.path.join(DRIVE_ROOT, "retbridge_preprocessed")
os.makedirs(PREP_ROOT, exist_ok=True)

# Where preprocessed ODIR metadata will live
ODIR_PREP_DIR = os.path.join(PREP_ROOT, "odir")
os.makedirs(ODIR_PREP_DIR, exist_ok=True)

# Original files
odir_xlsx = os.path.join(ODIR_RAW_ROOT, "ODIR-5K_Training_Annotations(Updated)_V2.xlsx")
odir_img_root = os.path.join(ODIR_RAW_ROOT, "ODIR-5K_Training_Images", "ODIR-5K_Training_Dataset")

print("Using ODIR XLSX:", odir_xlsx)
print("Using ODIR image root:", odir_img_root)

assert os.path.exists(odir_xlsx), f"Missing: {odir_xlsx}"
assert os.path.isdir(odir_img_root), f"Missing: {odir_img_root}"

# ---------- 1) Read Excel ----------
df = pd.read_excel(odir_xlsx)
print("Raw ODIR rows:", len(df))
print(df.head(3))

# Label columns expected by the codebase
label_cols = ["N", "D", "G", "C", "A", "H", "M", "O"]
for c in label_cols:
    if c not in df.columns:
        raise ValueError(f"Missing label column {c} in ODIR annotations")

# Clean fundus filename columns
for side in ["Left", "Right"]:
    col = f"{side}-Fundus"
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip()

# ---------- 2) Save master CSV ----------
odir_master_csv = os.path.join(ODIR_PREP_DIR, "odir_master.csv")
df.to_csv(odir_master_csv, index=False)
print("Saved ODIR master CSV ->", odir_master_csv)

# ---------- 3) Build per-eye table + split ----------
rows = []
for _, row in df.iterrows():
    pid = str(row["ID"])
    for side in ["Left", "Right"]:
        col = f"{side}-Fundus"
        if col not in df.columns:
            continue
        fname = row[col]
        if not isinstance(fname, str) or fname.strip() == "" or fname.lower() == "nan":
            continue

        sample_id = f"{pid}_{side.lower()}"
        rows.append(
            {
                "sample_id": sample_id,
                "ID": pid,
                "side": side.lower(),
                "filename": fname,
                **{c: int(row[c]) for c in label_cols},
            }
        )

per_eye = pd.DataFrame(rows)
print("Per-eye table shape:", per_eye.shape)
display(per_eye.head())

# Simple 80/10/10 split on eyes
per_eye = per_eye.sample(frac=1.0, random_state=42).reset_index(drop=True)

train_ids, tmp_ids = train_test_split(
    per_eye["sample_id"], test_size=0.2, random_state=42
)
val_ids, test_ids = train_test_split(
    tmp_ids, test_size=0.5, random_state=42
)

split_rows = []
for sid in per_eye["sample_id"]:
    if sid in train_ids.values:
        split = "train"
    elif sid in val_ids.values:
        split = "val"
    else:
        split = "test"
    split_rows.append({"sample_id": sid, "split": split})

odir_split_df = pd.DataFrame(split_rows)
odir_split_csv = os.path.join(ODIR_PREP_DIR, "odir_split.csv")
odir_split_df.to_csv(odir_split_csv, index=False)
print("Saved ODIR split CSV ->", odir_split_csv)
print(odir_split_df["split"].value_counts())
