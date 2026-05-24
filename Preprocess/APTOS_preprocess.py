# ==============================
# APTOS-2019 PREPROCESSING CELL
# ==============================
import os
import pandas as pd
from sklearn.model_selection import train_test_split

# ---------- PATHS (EDIT IF NEEDED) ----------
DRIVE_ROOT      = "/content/drive/MyDrive"
APTOS_RAW_ROOT  = os.path.join(DRIVE_ROOT, "APTOS-2019", "aptos2019-blindness-detection")
PREP_ROOT       = os.path.join(DRIVE_ROOT, "retbridge_preprocessed")
os.makedirs(PREP_ROOT, exist_ok=True)

APTOS_PREP_DIR  = os.path.join(PREP_ROOT, "aptos")
os.makedirs(APTOS_PREP_DIR, exist_ok=True)

aptos_train_csv = os.path.join(APTOS_RAW_ROOT, "train.csv")
aptos_img_root  = os.path.join(APTOS_RAW_ROOT, "train_images")

print("APTOS train CSV:", aptos_train_csv)
print("APTOS image root:", aptos_img_root)

assert os.path.exists(aptos_train_csv), f"Missing: {aptos_train_csv}"
assert os.path.isdir(aptos_img_root), f"Missing: {aptos_img_root}"

# ---------- 1) Read CSV + add image_path ----------
df = pd.read_csv(aptos_train_csv)
print("Raw APTOS rows:", len(df))
display(df.head())

# APTOS train.csv has 'id_code' and 'diagnosis'
if "id_code" not in df.columns or "diagnosis" not in df.columns:
    raise ValueError("APTOS train.csv must contain 'id_code' and 'diagnosis' columns")

df["image_path"] = "train_images/" + df["id_code"].astype(str) + ".png"

aptos_master_csv = os.path.join(APTOS_PREP_DIR, "aptos_master.csv")
df.to_csv(aptos_master_csv, index=False)
print("Saved APTOS master CSV ->", aptos_master_csv)

# ---------- 2) Train/val/test split (80/10/10, stratified by diagnosis) ----------
all_ids = df["id_code"].astype(str).values
labels = df["diagnosis"].values

train_ids, tmp_ids, train_y, tmp_y = train_test_split(
    all_ids, labels, test_size=0.2, random_state=42, stratify=labels
)
val_ids, test_ids, _, _ = train_test_split(
    tmp_ids, tmp_y, test_size=0.5, random_state=42, stratify=tmp_y
)

def build_split_df(ids, name):
    return pd.DataFrame({"id_code": ids, "split": name})

split_df = pd.concat(
    [
        build_split_df(train_ids, "train"),
        build_split_df(val_ids, "val"),
        build_split_df(test_ids, "test"),
    ],
    ignore_index=True,
)

aptos_split_csv = os.path.join(APTOS_PREP_DIR, "aptos_split.csv")
split_df.to_csv(aptos_split_csv, index=False)
print("Saved APTOS split CSV ->", aptos_split_csv)
print(split_df["split"].value_counts())
