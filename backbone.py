#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Stage 1: Shared Transformer Backbone Training (Minimal Working Version)
- Interface with brist1d_minimal_plus_2h_to_30m.npz
- Train shared backbone (Encoder-only Transformer)
- Consistent slice and metric output with baseline scripts: overall / post_meal / post_bolus / night
- Outputs: backbone_best.pt, metrics_backbone.json
"""

import os, json, math, random, time
import numpy as np
from typing import Dict, Tuple

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ========= Paths and Hyperparameters =========
NPZ_PATH = r"C:/Users/lzn/Desktop/finalProject/data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"  # Change to your path
OUT_DIR  = r"C:/Users/lzn/Desktop/finalProject/backbone"                       # Recommend using previous output directory
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 512
EPOCHS = 30
PATIENCE = 5                # Early stopping (by val MAE)
LR = 3e-4
WEIGHT_DECAY = 1e-2
CLIP_NORM = 1.0
USE_AMP = True              # Automatic Mixed Precision on CUDA
CLIP_PRED = (2.0, 25.0)     # mmol/L reasonable range
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)

# Transformer architecture
D_MODEL = 64
N_HEAD  = 4
N_LAYER = 4
FFN_DIM = 256
DROPOUT = 0.1

# ========= Utility Functions =========
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def atan2_to_hour(sin_val: np.ndarray, cos_val: np.ndarray) -> np.ndarray:
    ang = np.arctan2(sin_val, cos_val)
    ang = np.where(ang < 0, ang + 2*np.pi, ang)
    return ang / (2*np.pi) * 24.0

def rmse(y_true, y_pred): return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
def mae(y_true, y_pred):  return float(np.mean(np.abs(y_true - y_pred)))
def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

# ========= Dataset =========
class NPZWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, pid=None, t=None):
        self.X = X.astype(np.float32)   # (N, T=24, C=24)
        self.y = y.astype(np.float32)   # (N,)
        self.pid = pid
        self.t = t

    def __len__(self): return self.X.shape[0]

    def __getitem__(self, idx: int):
        item = {"X": self.X[idx], "y": self.y[idx]}
        if self.pid is not None: item["pid"] = self.pid[idx]
        if self.t   is not None: item["t"]   = self.t[idx]
        return item

# ========= Model =========
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 24):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, T, d_model)

    def forward(self, x):  # x: (B, T, d_model)
        T = x.size(1)
        return x + self.pe[:, :T, :]

class Backbone(nn.Module):
    def __init__(self, c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER,
                 dim_ff=FFN_DIM, dropout=DROPOUT, pool='mean'):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
                                               dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model, max_len=24)
        self.pool = pool
        self.head = nn.Linear(d_model, 1)

    def forward(self, x):  # x: (B, T, C)
        h = self.proj(x)          # (B,T,d_model)
        h = self.pos(h)
        h = self.encoder(h)       # (B,T,d_model)
        if self.pool == 'mean':
            h = h.mean(dim=1)     # (B,d_model)
        else:
            h = h[:, -1, :]
        out = self.head(h).squeeze(-1)  # (B,)
        return out

# ========= Evaluation (Aligned with Baselines) =========
@torch.no_grad()
def infer_batches(model, dl, device):
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    for batch in dl:
        X = batch["X"].to(device)
        y = batch["y"].cpu().numpy()
        pred = model(X).detach().cpu().numpy()
        ys.append(y); ps.append(pred)
        xm = batch["X"][:, -1, :].cpu().numpy()
        last_meal.append(xm[:, 18]); last_bolus.append(xm[:, 19])
        last_hsin.append(xm[:, 20]); last_hcos.append(xm[:, 21])

    y = np.concatenate(ys, 0)
    p = np.concatenate(ps, 0)
    # Clipping only for reporting (not during training)
    if CLIP_PRED is not None:
        p = np.clip(p, CLIP_PRED[0], CLIP_PRED[1])

    meal = np.concatenate(last_meal, 0); bolus = np.concatenate(last_bolus, 0)
    hsin = np.concatenate(last_hsin, 0); hcos = np.concatenate(last_hcos, 0)
    return y, p, meal, bolus, hsin, hcos

def metrics_by_slices(y, p, meal, bolus, hsin, hcos) -> Dict[str, Dict[str, float]]:
    res = {}
    res["overall"] = {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}
    # post meal
    m_mask = meal > MEAL_TH
    res["post_meal"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if m_mask.any():
        res["post_meal"] = {"MAE": mae(y[m_mask], p[m_mask]),
                            "RMSE": rmse(y[m_mask], p[m_mask]),
                            "R2": r2(y[m_mask], p[m_mask])}
    # post bolus
    b_mask = bolus > BOLUS_TH
    res["post_bolus"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if b_mask.any():
        res["post_bolus"] = {"MAE": mae(y[b_mask], p[b_mask]),
                             "RMSE": rmse(y[b_mask], p[b_mask]),
                             "R2": r2(y[b_mask], p[b_mask])}
    # night
    hours = atan2_to_hour(hsin, hcos)
    n_mask = (hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])
    res["night"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if n_mask.any():
        res["night"] = {"MAE": mae(y[n_mask], p[n_mask]),
                        "RMSE": rmse(y[n_mask], p[n_mask]),
                        "R2": r2(y[n_mask], p[n_mask])}
    return res

def evaluate(model, dl, device):
    y, p, meal, bolus, hsin, hcos = infer_batches(model, dl, device)
    return metrics_by_slices(y, p, meal, bolus, hsin, hcos)

# ========= Training =========
def train():
    set_seed(SEED)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(dev)
    print("Device:", device)

    # 1) Load NPZ
    npz = np.load(NPZ_PATH, allow_pickle=True)
    X_train, y_train = npz["X_train"], npz["y_train"]
    X_val,   y_val   = npz["X_val"],   npz["y_val"]
    X_test,  y_test  = npz["X_test"],  npz["y_test"]
    pid_train = npz.get("pid_train", None); t_train = npz.get("t_train", npz.get("time_train", None))
    pid_val   = npz.get("pid_val",   None); t_val   = npz.get("t_val",   npz.get("time_val", None))
    pid_test  = npz.get("pid_test",  None); t_test  = npz.get("t_test",  npz.get("time_test", None))
    assert X_train.shape[2] == 24, f"C should be 24, current {X_train.shape[2]}"

    # 2) DataLoader
    ds_train = NPZWindowDataset(X_train, y_train, pid_train, t_train)
    ds_val   = NPZWindowDataset(X_val,   y_val,   pid_val,   t_val)
    ds_test  = NPZWindowDataset(X_test,  y_test,  pid_test,  t_test)
    dl_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_val   = DataLoader(ds_val,   batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_test  = DataLoader(ds_test,  batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 3) Model/Optimizer
    model = Backbone(c_in=24).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.SmoothL1Loss(beta=1.0)   # Huber
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))
    
    best_val = float("inf"); best_state = None; best_epoch = -1
    no_improve = 0

    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0; n_samples = 0
        for batch in dl_train:
            X = batch["X"].to(device)          # (B,24,24)
            y = batch["y"].to(device)          # (B,)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                pred = model(X)                 # No clamping during training
                loss = crit(pred, y)

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(opt); scaler.update()
            total_loss += loss.detach().item() * X.size(0)
            n_samples += X.size(0)

        # Validation (early stopping by val MAE)
        model.eval()
        with torch.no_grad():
            y_val_np, p_val_np, meal, bolus, hsin, hcos = infer_batches(model, dl_val, device)
            val_mae = mae(y_val_np, p_val_np)

        print(f"Epoch {epoch:02d} | train_loss {total_loss/n_samples:.4f} | val_MAE {val_mae:.4f}")

        if val_mae + 1e-6 < best_val:
            best_val = val_mae
            best_state = {k: v.cpu() for k, v in model.state_dict().items()}
            best_epoch = epoch
            no_improve = 0
            torch.save(best_state, os.path.join(OUT_DIR, "backbone_best.pt"))
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print(f"Early stop at epoch {epoch} (best epoch {best_epoch}, val_MAE={best_val:.4f})")
                break

    # 4) Evaluation: Load best weights, compute val/test metrics and save
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    metrics = {
        "cfg": {
            "seed": SEED, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "best_epoch": best_epoch,
            "lr": LR, "weight_decay": WEIGHT_DECAY, "clip_pred": CLIP_PRED,
            "arch": {"d_model": D_MODEL, "n_head": N_HEAD, "n_layer": N_LAYER, "ffn": FFN_DIM, "dropout": DROPOUT}
        },
        "val":  evaluate(model, dl_val,  device),
        "test": evaluate(model, dl_test, device),
    }
    with open(os.path.join(OUT_DIR, "metrics_backbone.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved:", os.path.join(OUT_DIR, "backbone_best.pt"))
    print("Saved:", os.path.join(OUT_DIR, "metrics_backbone.json"))

if __name__ == "__main__":
    train()
