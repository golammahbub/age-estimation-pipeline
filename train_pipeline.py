import os

print("Mounted in /kaggle/input:", os.listdir("/kaggle/input"))
for root, _, files in os.walk("/kaggle/input"):
    for name in sorted(files):
        print(os.path.join(root, name))

import os
import shutil
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms

# =============================================================================
# 1. Configuration
# =============================================================================
SEEDS = (42, 102)
N_SPLITS = 5
AGE_MIN = 1.0
AGE_MAX = 110.0
AGE_SCALE = 110.0

CONVNEXT_EPOCHS = 28
EFFNET_EPOCHS = 28
WARMUP_EPOCHS = 3
BATCH_SIZE = 16
CONVNEXT_LR = 1.0e-4
EFFNET_LR = 1.5e-4
WEIGHT_DECAY = 1e-2
MSE_AGE_WEIGHT = 0.015
HUBER_AGE_WEIGHT = 0.10
BCE_SCALED_WEIGHT = 0.50

EXPECTED_ROWS = 96
NUM_WORKERS = 2
IMG_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")

CANDIDATE_DATA_ROOTS = [
    "/kaggle/input/datasets/mdgolammahbub/age-prediction-dataset",
    "/kaggle/input",
    ".",
]
WORK_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
CKPT_DIR = os.path.join(WORK_DIR, "checkpoints_optimal_v3")
OOF_CSV = os.path.join(WORK_DIR, "oof_optimal_v3.csv")
CANDIDATE_CSV = os.path.join(WORK_DIR, "submission_optimal_candidate.csv")
SUBMISSION_CSV = os.path.join(WORK_DIR, "submission.csv")

os.makedirs(WORK_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_cuda = device.type == "cuda"
scaler = torch.amp.GradScaler("cuda", enabled=use_cuda)
print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if use_cuda else ""))


def seed_everything(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 2. Data Discovery, Audit, Cleaning & Stratified 5-Fold Split
# =============================================================================
def discover_dataset():
    for root in CANDIDATE_DATA_ROOTS:
        if not os.path.exists(root):
            continue
        train_csv = test_csv = sample_csv = None
        img_map = {}
        raw_img_count = 0
        folder_counts = {}

        for dp, _, fns in os.walk(root):
            parts = {p.strip().lower() for p in dp.split(os.sep)}
            bucket = "training" if "training" in parts else ("validation" if "validation" in parts else "other")
            for fn in sorted(fns):
                low = fn.strip().lower()
                fp = os.path.join(dp, fn)
                if low in ("training.csv", "train.csv") and train_csv is None:
                    train_csv = fp
                elif low == "test.csv" and test_csv is None:
                    test_csv = fp
                elif low in ("sample-solution.csv", "sample_solution.csv") and sample_csv is None:
                    sample_csv = fp
                elif low.endswith(IMG_EXTS):
                    raw_img_count += 1
                    folder_counts[bucket] = folder_counts.get(bucket, 0) + 1
                    img_map.setdefault(low, fp)

        if train_csv and sample_csv and len(img_map) > 0:
            return root, train_csv, test_csv, sample_csv, img_map, raw_img_count, folder_counts

    raise FileNotFoundError("Could not locate training.csv, sample-solution.csv, and image files.")


DATA_ROOT, train_csv, test_csv, sample_csv, img_map, raw_img_count, folder_counts = discover_dataset()

raw_train = pd.read_csv(train_csv)
sub_template = pd.read_csv(sample_csv)

id_col = sub_template.columns[0]
age_col = sub_template.columns[1] if len(sub_template.columns) > 1 else "Age"
t_id_col = "Image" if "Image" in raw_train.columns else raw_train.columns[0]
t_age_col = "Age" if "Age" in raw_train.columns else raw_train.columns[1]

df = raw_train.copy()
n_initial = len(df)
df["Image"] = df[t_id_col].astype(str).str.strip()
df["Age"] = pd.to_numeric(df[t_age_col], errors="coerce")

df = df[df["Image"].str.len() > 0].copy()
df = df[df["Age"].notna() & np.isfinite(df["Age"]) & (df["Age"] > 0.0)].copy()
df["Age"] = df["Age"].clip(AGE_MIN, AGE_MAX)
df = df.drop_duplicates(subset=["Image"], keep="first").reset_index(drop=True)

df["path"] = df["Image"].str.lower().map(img_map)
df = df[df["path"].notna()].reset_index(drop=True)

valid_rows = []
corrupt_skipped = 0
for row in df.itertuples(index=False):
    try:
        with Image.open(row.path) as im:
            im.verify()
        with Image.open(row.path) as im2:
            _ = ImageOps.exif_transpose(im2).convert("RGB")
        valid_rows.append(row)
    except Exception:
        corrupt_skipped += 1

train_df = pd.DataFrame(valid_rows).reset_index(drop=True)
assert len(train_df) > 0, "No valid training rows found after cleaning."

bins = pd.qcut(train_df["Age"], q=10, labels=False, duplicates="drop")
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEEDS[0])
train_df["fold"] = -1
for fold, (_, val_idx) in enumerate(skf.split(train_df, bins)):
    train_df.loc[val_idx, "fold"] = fold

sample_ids_low = set(sub_template[id_col].astype(str).str.strip().str.lower())
matched_sample_count = sum(sid in img_map for sid in sample_ids_low)

print(f"Data root           : {DATA_ROOT}")
print(f"Image folders       : {folder_counts} | raw={raw_img_count} | unique={len(img_map)}")
print(f"Training rows       : {n_initial} initial -> {len(train_df)} clean (corrupt skipped={corrupt_skipped})")
print(f"Sample CSV rows     : {len(sub_template)} | matched images={matched_sample_count} | fallback={len(sub_template) - matched_sample_count}")
if test_csv:
    t_df = pd.read_csv(test_csv)
    t_ids_low = set(t_df.iloc[:, 0].astype(str).str.strip().str.lower())
    print(f"test.csv rows       : {len(t_df)} | overlap with sample-solution={len(t_ids_low & sample_ids_low)}")

# Optional error & bracket audit if a prior oof_optimal_v2.csv exists
for prev_oof in (os.path.join(WORK_DIR, "oof_optimal_v2.csv"), "oof_optimal_v2.csv"):
    if os.path.exists(prev_oof):
        p_df = pd.read_csv(prev_oof)
        p_col = "oof_final" if "oof_final" in p_df.columns else "oof_blend"
        if p_col in p_df.columns and "Age" in p_df.columns:
            p_df["sq_err"] = (p_df[p_col] - p_df["Age"]) ** 2
            p_df["abs_err"] = (p_df[p_col] - p_df["Age"]).abs()
            p_df["bracket"] = pd.cut(
                p_df["Age"],
                bins=[0, 15, 30, 50, 70, 120],
                labels=["0-15", "16-30", "31-50", "51-70", "71+"],
                right=True,
            )
            print("\n--- Prior OOF Error by Age Bracket ---")
            for br, grp in p_df.groupby("bracket", observed=False):
                if len(grp) > 0:
                    print(f"  {str(br):6s} (n={len(grp):3d}): RMSE={np.sqrt(grp['sq_err'].mean()):.2f} | MAE={grp['abs_err'].mean():.2f}")
            print("--- Top 5 Prior Squared Errors ---")
            print(p_df.sort_values("sq_err", ascending=False)[["Image", "Age", p_col, "abs_err", "sq_err"]].head(5).to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        break

# =============================================================================
# 3. Transforms, Dataset & Architecture-Safe Backbone Loading
# =============================================================================
train_tf = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.RandomResizedCrop(224, scale=(0.85, 1.0)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=6),
    transforms.ColorJitter(brightness=0.08, contrast=0.08, saturation=0.06),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

val_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


class AgeDataset(Dataset):
    def __init__(self, paths, ages=None, tfm=None):
        self.paths = list(paths)
        self.ages = None if ages is None else np.asarray(ages, dtype=np.float32)
        self.tfm = tfm

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        with Image.open(self.paths[idx]) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
        x = self.tfm(rgb) if self.tfm else rgb
        if self.ages is None:
            return x
        y_raw = float(self.ages[idx])
        y_scaled = float(np.clip(y_raw / AGE_SCALE, 0.0, 1.0))
        return (
            x,
            torch.tensor(y_scaled, dtype=torch.float32),
            torch.tensor(y_raw, dtype=torch.float32),
        )


def infer_is_timm_state_dict(state_dict: dict) -> bool:
    keys = tuple(state_dict.keys())
    return any(k.startswith(("stem.", "stages.", "conv_stem.", "blocks.")) for k in keys)


def build_backbone(arch: str, allow_pretrained: bool = True, prefer_timm: bool = True) -> nn.Module:
    if arch == "convnext":
        if prefer_timm:
            try:
                import timm
                return timm.create_model(
                    "convnext_small.fb_in22k_ft_in1k",
                    pretrained=allow_pretrained,
                    num_classes=1,
                    drop_rate=0.2,
                ).to(device)
            except Exception:
                pass
        weights = models.ConvNeXt_Small_Weights.DEFAULT if allow_pretrained else None
        try:
            net = models.convnext_small(weights=weights)
        except Exception:
            net = models.convnext_small(weights=None)
        in_f = net.classifier[-1].in_features
        net.classifier[-1] = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, 1))
        return net.to(device)

    if arch == "effnet":
        if prefer_timm:
            try:
                import timm
                return timm.create_model(
                    "tf_efficientnetv2_s.in21k_ft_in1k",
                    pretrained=allow_pretrained,
                    num_classes=1,
                    drop_rate=0.2,
                ).to(device)
            except Exception:
                pass
        weights = models.EfficientNet_V2_S_Weights.DEFAULT if allow_pretrained else None
        try:
            net = models.efficientnet_v2_s(weights=weights)
        except Exception:
            net = models.efficientnet_v2_s(weights=None)
        in_f = net.classifier[-1].in_features
        net.classifier[-1] = nn.Sequential(nn.Dropout(0.2), nn.Linear(in_f, 1))
        return net.to(device)

    raise ValueError(f"Unsupported architecture: {arch}")


def load_checkpoint_model(arch: str, ckpt_path: str) -> nn.Module:
    raw_obj = torch.load(ckpt_path, map_location=device)
    state_dict = raw_obj["state_dict"] if isinstance(raw_obj, dict) and "state_dict" in raw_obj else raw_obj
    is_timm = infer_is_timm_state_dict(state_dict)
    model = build_backbone(arch, allow_pretrained=False, prefer_timm=is_timm)
    model.load_state_dict(state_dict)
    return model


def get_scheduler(optimizer, epochs: int, warmup_epochs: int = WARMUP_EPOCHS):
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-6
    )
    if warmup_epochs <= 0 or epochs <= warmup_epochs:
        return cosine
    warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs
    )
    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs]
    )


@torch.no_grad()
def eval_loader(model: nn.Module, loader: DataLoader):
    model.eval()
    preds, targets = [], []
    for xb, _, yb_raw in loader:
        xb = xb.to(device, non_blocking=use_cuda)
        with torch.amp.autocast("cuda", enabled=use_cuda):
            logits = model(xb).squeeze(-1)
        ages = torch.sigmoid(logits.float()).cpu().numpy() * AGE_SCALE
        preds.append(np.clip(ages, AGE_MIN, AGE_MAX))
        targets.append(yb_raw.numpy())
    return np.concatenate(preds), np.concatenate(targets)


# =============================================================================
# 4. Multi-Seed 5-Fold Training with RMSE-Aligned Hybrid Loss
# =============================================================================
def train_arch_multiseed(arch: str, epochs: int, lr: float):
    seed_oofs = []
    ckpt_paths = []

    for seed in SEEDS:
        seed_everything(seed)
        oof_file = os.path.join(CKPT_DIR, f"{arch}_seed{seed}_oof.npy")
        oof = np.load(oof_file) if os.path.exists(oof_file) else np.zeros(len(train_df), dtype=np.float64)

        bce_loss = nn.BCEWithLogitsLoss()
        mse_loss = nn.MSELoss()
        huber_loss = nn.SmoothL1Loss(beta=2.0)

        for fold in range(N_SPLITS):
            tr_sub = train_df[train_df["fold"] != fold]
            va_sub = train_df[train_df["fold"] == fold]
            va_idx = va_sub.index.to_numpy()
            ckpt_path = os.path.join(CKPT_DIR, f"{arch}_seed{seed}_fold{fold}.pt")
            ckpt_paths.append(ckpt_path)

            va_loader = DataLoader(
                AgeDataset(va_sub["path"], va_sub["Age"], val_tf),
                batch_size=BATCH_SIZE,
                shuffle=False,
                num_workers=NUM_WORKERS,
                pin_memory=use_cuda,
            )

            if os.path.exists(ckpt_path) and np.all(oof[va_idx] > 0):
                continue

            if os.path.exists(ckpt_path):
                model = load_checkpoint_model(arch, ckpt_path)
                p_val, _ = eval_loader(model, va_loader)
                oof[va_idx] = p_val
                np.save(oof_file, oof)
                continue

            tr_loader = DataLoader(
                AgeDataset(tr_sub["path"], tr_sub["Age"], train_tf),
                batch_size=BATCH_SIZE,
                shuffle=True,
                num_workers=NUM_WORKERS,
                pin_memory=use_cuda,
            )

            model = build_backbone(arch, allow_pretrained=True, prefer_timm=True)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
            scheduler = get_scheduler(optimizer, epochs=epochs, warmup_epochs=WARMUP_EPOCHS)

            best_rmse = float("inf")
            best_preds = None

            for _ in range(epochs):
                model.train()
                for xb, yb_scaled, yb_raw in tr_loader:
                    xb = xb.to(device, non_blocking=use_cuda)
                    yb_scaled = yb_scaled.to(device, non_blocking=use_cuda)
                    yb_raw = yb_raw.to(device, non_blocking=use_cuda)

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_cuda):
                        logits = model(xb).squeeze(-1)
                        pred_ages = torch.sigmoid(logits.float()) * AGE_SCALE
                        loss = (
                            BCE_SCALED_WEIGHT * bce_loss(logits.float(), yb_scaled)
                            + MSE_AGE_WEIGHT * mse_loss(pred_ages, yb_raw)
                            + HUBER_AGE_WEIGHT * huber_loss(pred_ages, yb_raw)
                        )

                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.5)
                    scaler.step(optimizer)
                    scaler.update()

                scheduler.step()

                p_val, y_val = eval_loader(model, va_loader)
                rmse = float(np.sqrt(np.mean((p_val - y_val) ** 2)))
                if rmse < best_rmse:
                    best_rmse = rmse
                    best_preds = p_val
                    torch.save(model.state_dict(), ckpt_path)

            oof[va_idx] = best_preds
            np.save(oof_file, oof)

        seed_rmse = float(np.sqrt(np.mean((oof - train_df["Age"].to_numpy()) ** 2)))
        print(f"[{arch}] Seed {seed} 5-Fold OOF RMSE: {seed_rmse:.4f}")
        seed_oofs.append(oof)

    mean_oof = np.mean(np.vstack(seed_oofs), axis=0)
    tot_rmse = float(np.sqrt(np.mean((mean_oof - train_df["Age"].to_numpy()) ** 2)))
    tot_mae = float(np.mean(np.abs(mean_oof - train_df["Age"].to_numpy())))
    print(f"=== [{arch}] Multi-Seed 5-Fold OOF RMSE: {tot_rmse:.4f} | MAE: {tot_mae:.4f} ===\n")
    return mean_oof, ckpt_paths


oof_cnx, cnx_ckpts = train_arch_multiseed("convnext", epochs=CONVNEXT_EPOCHS, lr=CONVNEXT_LR)
oof_eff, eff_ckpts = train_arch_multiseed("effnet", epochs=EFFNET_EPOCHS, lr=EFFNET_LR)

# =============================================================================
# 5. Out-of-Fold Weight Search & Linear Calibration Check
# =============================================================================
y_true = train_df["Age"].to_numpy(dtype=np.float64)

best_w_cnx = 1.0
best_raw_rmse = float("inf")
best_oof_raw = None

for w_c in np.linspace(0.0, 1.0, 101):
    blend = w_c * oof_cnx + (1.0 - w_c) * oof_eff
    rmse = float(np.sqrt(np.mean((blend - y_true) ** 2)))
    if rmse < best_raw_rmse:
        best_raw_rmse = rmse
        best_w_cnx = float(w_c)
        best_oof_raw = blend

best_w_eff = 1.0 - best_w_cnx

oof_cal = np.zeros_like(best_oof_raw)
slopes, intercepts = [], []
for fold in range(N_SPLITS):
    tr_m = (train_df["fold"] != fold).to_numpy()
    va_m = (train_df["fold"] == fold).to_numpy()
    s, b = np.polyfit(best_oof_raw[tr_m], y_true[tr_m], deg=1)
    slopes.append(float(s))
    intercepts.append(float(b))
    oof_cal[va_m] = np.clip(s * best_oof_raw[va_m] + b, AGE_MIN, AGE_MAX)

cal_rmse = float(np.sqrt(np.mean((oof_cal - y_true) ** 2)))
use_cal = cal_rmse < best_raw_rmse
final_cv_rmse = min(best_raw_rmse, cal_rmse)
final_oof = oof_cal if use_cal else best_oof_raw
final_mae = float(np.mean(np.abs(final_oof - y_true)))

pd.DataFrame({
    "Image": train_df["Image"],
    "Age": y_true,
    "fold": train_df["fold"],
    "oof_convnext": oof_cnx,
    "oof_effnet": oof_eff,
    "oof_blend": best_oof_raw,
    "oof_final": final_oof,
}).to_csv(OOF_CSV, index=False)

print(f"Blend Weights     : ConvNeXt={best_w_cnx:.2f}, EffNet={best_w_eff:.2f}")
print(f"Raw Blend RMSE    : {best_raw_rmse:.4f}")
print(f"Calibrated RMSE   : {cal_rmse:.4f} (use_cal={use_cal})")
print(f"Final OOF RMSE    : {final_cv_rmse:.4f} | Final OOF MAE: {final_mae:.4f}")

# =============================================================================
# 6. 4x TTA Inference, Fallback & Submission Export
# =============================================================================
def tta_4x(pil_img: Image.Image):
    base = ImageOps.exif_transpose(pil_img).convert("RGB")
    flip = ImageOps.mirror(base)
    bright = transforms.functional.adjust_brightness(base, 1.05)
    bright_flip = ImageOps.mirror(bright)
    return [val_tf(img) for img in (base, flip, bright, bright_flip)]


@torch.no_grad()
def predict_tta_all_ckpts(arch: str, ckpt_list, ids):
    ckpt_preds = []
    for ckpt_path in ckpt_list:
        model = load_checkpoint_model(arch, ckpt_path)
        model.eval()
        vals = []
        for raw_id in ids:
            p = img_map.get(str(raw_id).strip().lower())
            if p and os.path.exists(p):
                with Image.open(p) as im:
                    batch = torch.stack(tta_4x(im), dim=0).to(device, non_blocking=use_cuda)
                with torch.amp.autocast("cuda", enabled=use_cuda):
                    logits = model(batch).squeeze(-1)
                ages = torch.sigmoid(logits.float()).cpu().numpy() * AGE_SCALE
                vals.append(float(np.mean(np.clip(ages, AGE_MIN, AGE_MAX))))
            else:
                vals.append(np.nan)
        ckpt_preds.append(vals)

    arr = np.vstack(ckpt_preds)
    matched = np.isfinite(arr).any(axis=0)
    out = np.full(len(ids), np.nan, dtype=np.float64)
    out[matched] = np.nanmean(arr[:, matched], axis=0)
    return out, matched


test_ids = sub_template[id_col].tolist()
p_cnx, matched_mask = predict_tta_all_ckpts("convnext", cnx_ckpts, test_ids)
p_eff, _ = predict_tta_all_ckpts("effnet", eff_ckpts, test_ids)

n_matched = int(matched_mask.sum())
matched_blend = best_w_cnx * p_cnx[matched_mask] + best_w_eff * p_eff[matched_mask]
if use_cal:
    matched_final = float(np.mean(slopes)) * matched_blend + float(np.mean(intercepts))
else:
    matched_final = matched_blend

fallback_median = float(np.median(y_true))
final_ages = np.full(len(test_ids), fallback_median, dtype=np.float64)
final_ages[matched_mask] = matched_final
final_ages = np.clip(final_ages, AGE_MIN, AGE_MAX)

out_df = pd.DataFrame({id_col: sub_template[id_col], age_col: final_ages})
assert len(out_df) == EXPECTED_ROWS, f"Expected {EXPECTED_ROWS} rows, got {len(out_df)}"
assert list(out_df.columns) == ["Image", "Age"], f"Unexpected columns: {list(out_df.columns)}"
assert out_df.isna().sum().sum() == 0, "NaNs found in output submission."
assert np.isfinite(final_ages).all() and (final_ages >= AGE_MIN).all() and (final_ages <= AGE_MAX).all()

out_df.to_csv(CANDIDATE_CSV, index=False, lineterminator="\n")
shutil.copy2(CANDIDATE_CSV, SUBMISSION_CSV)

print(f"\nSaved {SUBMISSION_CSV} ({os.path.getsize(SUBMISSION_CSV)} bytes) and {CANDIDATE_CSV}.")
print(f"Matched test rows: {n_matched}/{len(out_df)} | Fallback rows: {len(out_df) - n_matched} (median={fallback_median:.2f})")
print(out_df.head(10).to_string(index=False))
