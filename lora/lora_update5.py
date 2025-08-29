#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段2：冻结共享主干 + LoRA 逐患者微调 — lora_update5（极值友好 + 校准约束 + r=0对照）
================================================================================
针对 v4 暴露的问题（极端 BG 区间误差大、餐/大剂量后退化、校准 a<1 & b>0 偏移、患者间方差大），作出如下改进：

1) **极值与事件重权**（Loss Reweighting）：
   w = 1 + w_low*1[y<3.9] + w_high*1[y>=13.9] + w_meal*1[meal>0.3] + w_bolus*1[bolus>0.3] + w_night*1[00:00~06:00]
   默认：w_low=0.6, w_high=0.5, w_meal=0.2, w_bolus=0.3, w_night=0.2。

2) **校准头正则化**（AffineCalib Regularization）：
   在损失中加入 λa*(a-1)^2 + λb*b^2，抑制 a≪1 与 |b|≫0 的“仿射顶替”。默认 λa=λb=0.02。
   同时 **降低校准头学习率**（0.5×lr），避免其压制 LoRA。

3) **保存 r=0（仅仿射）对照**：
   每位患者先快速训练一个 rank=0 的对照（短训练：epochs=12，patience=3），在 metrics 中记录，便于评估 LoRA 的净增益。

4) **其余保持与 v4 对齐**：
   仍使用 SmoothL1 + σ 中和、夜间友好的复合验证指标（0.5*overall + 0.15*post_bolus + 0.35*night）、
   长尾患者网格 rank 搜索（{8,12,16,24,32}），评估期 clip 到 [2,25]。

使用提示：
- 只想验证 P05/P21：把 EVAL_PID_WHITELIST = ["P05","P21"]
- 主干权重路径 BACKBONE_CKPT 与 NPZ_PATH 请根据你的目录确认
"""

import os, math, json, random, time, shutil
from typing import Dict, Tuple, List
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ================== 路径与全局配置 ==================
NPZ_PATH      = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
BACKBONE_CKPT = "./backbone/backbone_best.pt"
OUT_DIR       = "./lora_update5"
os.makedirs(OUT_DIR, exist_ok=True)

RUN_ID = time.strftime("%Y%m%d-%H%M%S")
METRICS_JSON = os.path.join(OUT_DIR, f"metrics_lora_{RUN_ID}.json")
PREDS_CSV    = os.path.join(OUT_DIR, f"preds_lora_{RUN_ID}.csv")
# 同步写“latest”（运行前先清理，避免读到旧坏值）
METRICS_JSON_LATEST = os.path.join(OUT_DIR, "metrics_lora.json")
PREDS_CSV_LATEST    = os.path.join(OUT_DIR, "preds_lora.csv")

SEED = 42
BATCH_SIZE = 512
GLOBAL_EPOCHS   = 30
GLOBAL_PATIENCE = 5
LR = 3e-4
LR_SLICE = LR                 # 长尾与全局相同
WEIGHT_DECAY = 0.0
CLIP_NORM = 1.0
USE_AMP = True
CLIP_PRED = (2.0, 25.0)
SAVE_LORA_WEIGHTS = True

# 长尾网格设置
GRID_PIDS = {5, 21}
GRID_RANKS = [8, 12, 16, 24, 32]
GRID_MAX_EPOCHS = 60
GRID_PATIENCE   = 10
SLICE_PATIENCE  = 5
MIN_EPOCHS_PER_PID = {5: 8, 21: 6}

# 只评估白名单（None=全量）
EVAL_PID_WHITELIST = None  # 例如 ["P05", "P21"]

# LoRA 固定配置
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# 评估切片
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)
LOW_THR, HIGH_THR = 3.9, 13.9

# 极值与事件权重（可按需调整）
W_LOW   = 0.6
W_HIGH  = 0.5
W_MEAL  = 0.2
W_BOLUS = 0.3
W_NIGHT = 0.2

# 校准正则系数（越大越强）
LAMBDA_A = 0.02
LAMBDA_B = 0.02

# r=0（仅仿射）对照的快速训练轮次
R0_EPOCHS   = 12
R0_PATIENCE = 3

# 与阶段1一致的骨干结构
D_MODEL = 64
N_HEAD  = 4
N_LAYER = 4
FFN_DIM = 256
DROPOUT = 0.1

# ================== 实用函数 ==================
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def norm_pid_to_int(pid) -> int:
    s = str(pid); digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else -1

def atan2_to_hour(sin_val: np.ndarray, cos_val: np.ndarray) -> np.ndarray:
    ang = np.arctan2(sin_val, cos_val)
    ang = np.where(ang < 0, ang + 2*np.pi, ang)
    return ang/(2*np.pi)*24.0

def rmse(y_true, y_pred): return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

def mae(y_true, y_pred):  return float(np.mean(np.abs(y_true - y_pred)))

def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

# ================== 数据集 ==================
class NPZWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y_std: np.ndarray = None, y_mm: np.ndarray = None, pid=None, t=None):
        self.X = X.astype(np.float32)
        self.y_std = None if y_std is None else y_std.astype(np.float32)
        self.y_mm  = None if y_mm  is None else y_mm.astype(np.float32)
        self.pid = pid; self.t = t
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx: int):
        item = {"X": self.X[idx]}
        if self.y_std is not None: item["y_std"] = self.y_std[idx]
        if self.y_mm  is not None: item["y_mm"]  = self.y_mm[idx]
        if self.pid is not None: item["pid"] = self.pid[idx]
        if self.t   is not None: item["t"]   = self.t[idx]
        return item

# ================== 模型 ==================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 24):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):  # (B,T,d)
        return x + self.pe[:, :x.size(1), :]

class Backbone(nn.Module):
    def __init__(self, c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER,
                 dim_ff=FFN_DIM, dropout=DROPOUT, pool="mean"):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model, max_len=24)
        self.pool = pool
        self.head = nn.Linear(d_model, 1)  # bias=True
    def forward(self, x):  # (B,T,C)
        h = self.proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = h.mean(dim=1) if self.pool == "mean" else h[:, -1, :]
        return self.head(h).squeeze(-1)

# ---------- LoRA ----------
class LoRAAdapter(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        assert isinstance(linear, nn.Linear)
        self.linear = linear
        for p in self.linear.parameters(): p.requires_grad = False
        self.r = int(r)
        if self.r > 0:
            self.lora_A = nn.Linear(linear.in_features, self.r, bias=False)
            self.lora_B = nn.Linear(self.r, linear.out_features, bias=False)
            nn.init.kaiming_uniform_(self.lora_A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)
            self.scaling = float(alpha) / float(self.r)
            self.dropout = nn.Dropout(dropout)
        else:
            self.lora_A = None
    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None:
            return out
        if self.lora_A.weight.device != x.device:
            self.lora_A.to(x.device); self.lora_B.to(x.device)
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling
    @property
    def weight(self): return self.linear.weight
    @property
    def bias(self):   return self.linear.bias
    @property
    def in_features(self):  return self.linear.in_features
    @property
    def out_features(self): return self.linear.out_features

def inject_lora_into_backbone(model: Backbone, r: int, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
    try: model_device = next(model.parameters()).device
    except StopIteration: model_device = torch.device("cpu")
    def _to_dev(m): m.to(model_device); return m
    model.proj = _to_dev(LoRAAdapter(model.proj, r, alpha, dropout))
    for layer in model.encoder.layers:
        layer.self_attn.out_proj = _to_dev(LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout))
        layer.linear1 = _to_dev(LoRAAdapter(layer.linear1, r, alpha, dropout))
        layer.linear2 = _to_dev(LoRAAdapter(layer.linear2, r, alpha, dropout))
    for p in model.head.parameters(): p.requires_grad = False
    return model

def lora_parameters(model: nn.Module):
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n: yield p

def enable_bitfit_biases(model: Backbone):
    if getattr(model.head, "bias", None) is not None:
        model.head.bias.requires_grad = True
    if hasattr(model.encoder, "layers") and len(model.encoder.layers) > 0:
        last = model.encoder.layers[-1]
        if getattr(last, "norm1", None) is not None and getattr(last.norm1, "bias", None) is not None:
            last.norm1.bias.requires_grad = True
        if getattr(last, "norm2", None) is not None and getattr(last.norm2, "bias", None) is not None:
            last.norm2.bias.requires_grad = True

# ---------- 每患者仿射校准 ----------
class AffineCalib(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Parameter(torch.tensor(1.0))
        self.b = nn.Parameter(torch.tensor(0.0))
    def forward(self, x):  # x: mmol/L
        return self.a * x + self.b

@torch.no_grad()
def warm_start_affine(calib: nn.Module, model: nn.Module,
                      Xtr: np.ndarray, ytr_mm: np.ndarray,
                      device: torch.device, max_samples: int = 8000):
    """冻结主干对训练集做一次前向，最小二乘拟合 y ≈ a*base + b，给 a,b 初值。"""
    model.eval()
    idx = np.arange(len(Xtr))
    if len(idx) > max_samples:
        np.random.shuffle(idx)
        idx = idx[:max_samples]
    xs = torch.from_numpy(Xtr[idx]).to(device, non_blocking=True)
    bs = 2048
    base_list = []
    for i in range(0, xs.size(0), bs):
        base_list.append(model(xs[i:i+bs]).detach().cpu().numpy())
    base = np.concatenate(base_list, 0).astype(np.float64)
    y    = ytr_mm[idx].astype(np.float64)
    m_x = base.mean(); m_y = y.mean()
    var_x = np.var(base) + 1e-8
    cov_xy = np.mean((base - m_x)*(y - m_y))
    a = float(cov_xy / var_x)
    b = float(m_y - a * m_x)
    a = float(np.clip(a, 0.5, 1.5))
    b = float(np.clip(b, -3.0, 3.0))
    calib.a.data.fill_(a); calib.b.data.fill_(b)
    print(f"[warm-start] init affine: a={a:.3f}, b={b:.3f} (n={len(idx)})")

# ================== 评估 ==================
@torch.no_grad()
def infer_batches(model, dl, device):
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    for batch in dl:
        X = batch["X"].to(device)
        y = batch["y_mm"].cpu().numpy() if "y_mm" in batch else batch["y"].cpu().numpy()
        pred = model(X).detach().cpu().numpy()  # mmol/L
        ys.append(y); ps.append(pred)
        xm = batch["X"][:, -1, :].cpu().numpy()
        last_meal.append(xm[:, 18]); last_bolus.append(xm[:, 19])
        last_hsin.append(xm[:, 20]); last_hcos.append(xm[:, 21])
    y = np.concatenate(ys, 0)
    p = np.concatenate(ps, 0)
    if CLIP_PRED is not None:
        p = np.clip(p, CLIP_PRED[0], CLIP_PRED[1])
    meal = np.concatenate(last_meal, 0); bolus = np.concatenate(last_bolus, 0)
    hsin = np.concatenate(last_hsin, 0); hcos = np.concatenate(last_hcos, 0)
    return y, p, meal, bolus, hsin, hcos

def metrics_by_slices(y, p, meal, bolus, hsin, hcos) -> Dict[str, Dict[str, float]]:
    res = {}
    res["overall"] = {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}
    m_mask = meal > MEAL_TH
    res["post_meal"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if m_mask.any():
        res["post_meal"] = {"MAE": mae(y[m_mask], p[m_mask]),
                            "RMSE": rmse(y[m_mask], p[m_mask]),
                            "R2": r2(y[m_mask], p[m_mask])}
    b_mask = bolus > BOLUS_TH
    res["post_bolus"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if b_mask.any():
        res["post_bolus"] = {"MAE": mae(y[b_mask], p[b_mask]),
                             "RMSE": rmse(y[b_mask], p[b_mask]),
                             "R2": r2(y[b_mask], p[b_mask])}
    hours = atan2_to_hour(hsin, hcos)
    n_mask = (hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])
    res["night"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if n_mask.any():
        res["night"] = {"MAE": mae(y[n_mask], p[n_mask]),
                        "RMSE": rmse(y[n_mask], p[n_mask]),
                        "R2": r2(y[n_mask], p[n_mask])}
    return res

@torch.no_grad()
def evaluate(model, dl, device):
    y, p, meal, bolus, hsin, hcos = infer_batches(model, dl, device)
    return metrics_by_slices(y, p, meal, bolus, hsin, hcos), y, p

# 选择指标：夜间更重
def composite_val_score(m: Dict[str, Dict[str, float]]) -> float:
    ov = m["overall"]["MAE"]
    pb = m.get("post_bolus", {}).get("MAE", ov)
    nt = m.get("night", {}).get("MAE", ov)
    return 0.5*ov + 0.15*pb + 0.35*nt

# ================== 训练（单配置） ==================
def train_patient_with_cfg(model_base_sd: Dict[str, torch.Tensor],
                           backbone_cfg: Dict,
                           Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                           pid: str, device: torch.device,
                           lora_rank: int, epochs: int, patience: int,
                           lr: float, slice_focus: bool):

    # per-patient z-score
    mu = float(np.mean(ytr_mm)); sigma = float(np.std(ytr_mm))
    if sigma <= 1e-6: sigma = 1.0
    ytr_std = (ytr_mm - mu) / sigma

    dl_tr = DataLoader(NPZWindowDataset(Xtr, y_std=ytr_std, y_mm=ytr_mm), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, y_mm=yva_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, y_mm=yte_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 构建主干 → 注入 LoRA → to(device) → 冻结/解冻 → BitFit
    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"],
                     num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank)
    model.to(device)
    for p in model.parameters(): p.requires_grad = False
    for p in lora_parameters(model): p.requires_grad = True
    enable_bitfit_biases(model)

    # 每患者仿射校准 + warm-start
    calib = AffineCalib().to(device)
    warm_start_affine(calib, model, Xtr, ytr_mm, device)

    # 参数分组（注意：校准 LR 下调为 0.5×lr）
    lora_params = [p for n,p in model.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]
    bias_params = []
    if getattr(model.head, "bias", None) is not None and model.head.bias.requires_grad:
        bias_params.append(model.head.bias)
    last = model.encoder.layers[-1]
    for ln_name in ["norm1","norm2"]:
        ln = getattr(last, ln_name, None)
        if ln is not None and getattr(ln, "bias", None) is not None and ln.bias.requires_grad:
            bias_params.append(ln.bias)

    opt = torch.optim.AdamW([
        {"params": lora_params,        "lr": lr,         "weight_decay": WEIGHT_DECAY},
        {"params": bias_params,        "lr": lr * 0.1,   "weight_decay": 0.0},
        {"params": calib.parameters(), "lr": lr * 0.5,   "weight_decay": 0.0}
    ], weight_decay=0.0)

    crit = nn.SmoothL1Loss(beta=1.0, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=1/3, patience=2, min_lr=1e-5
    )

    best_score = float("inf"); best_lora_sd = None; best_calib_sd = None
    best_epoch = -1; no_improve = 0

    for epoch in range(1, epochs+1):
        model.train(); calib.train()
        total_loss = 0.0; n_samples = 0
        for batch_idx, batch in enumerate(dl_tr):
            X = batch["X"].to(device)
            y_std = batch["y_std"].to(device)         # 标准化目标
            y_mm  = batch["y_mm"].to(device)          # mmol/L 目标（用于权重）
            opt.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                base = model(X)            # mmol/L
                pred = calib(base)         # 校准后的 mmol/L
                pred_std = (pred - mu) / float(sigma)
                loss_per = crit(pred_std, y_std)  # (B,)

                # 事件与极值权重
                xm = X[:, -1, :]
                w = torch.ones_like(y_std)
                w = w + W_MEAL  * (xm[:, 18] > MEAL_TH).float()
                w = w + W_BOLUS * (xm[:, 19] > BOLUS_TH).float()
                hours = torch.atan2(xm[:,20], xm[:,21])
                hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
                w = w + W_NIGHT * ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()
                w = w + W_LOW   * (y_mm < LOW_THR).float()
                w = w + W_HIGH  * (y_mm >= HIGH_THR).float()

                # σ-中和 + 校准正则
                data_loss = (loss_per * (float(sigma) * w)).mean()
                reg_loss  = LAMBDA_A * (calib.a - 1.0)**2 + LAMBDA_B * (calib.b**2)
                loss = data_loss + reg_loss

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(list(lora_parameters(model)) + list(calib.parameters()), CLIP_NORM)
            scaler.step(opt); scaler.update()

            total_loss += loss.detach().item() * X.size(0)
            n_samples += X.size(0)
            if batch_idx == 0 and epoch == 1:
                print(f"[{pid}|r={lora_rank}] base(mm):{float(base.min()):.2f}~{float(base.max()):.2f} | pred(mm):{float(pred.min()):.2f}~{float(pred.max()):.2f}")

        # 验证：slice_focus 用分段加权指标
        model.eval(); calib.eval()
        with torch.no_grad():
            class Wrapped(nn.Module):
                def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
                def forward(self, x): return self.c(self.m(x))
            wrapped = Wrapped(model, calib).to(device)
            m_val, _, _ = evaluate(wrapped, dl_va, device)
            score = composite_val_score(m_val) if slice_focus else m_val["overall"]["MAE"]

        scheduler.step(score)

        # 最小 epoch 约束（长尾强制跑够）
        min_epochs = MIN_EPOCHS_PER_PID.get(norm_pid_to_int(pid), 0)
        if score + 1e-6 < best_score:
            best_score = score; best_epoch = epoch; no_improve = 0
            best_lora_sd  = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
            best_calib_sd = {k: v.detach().cpu() for k, v in calib.state_dict().items()}
        else:
            no_improve += 1
            hit_pat = (no_improve >= (SLICE_PATIENCE if slice_focus else patience))
            if (epoch >= max(min_epochs, 1)) and hit_pat:
                break

    # 载入最佳 LoRA & Calib
    if best_lora_sd is not None:
        msd = model.state_dict(); msd.update(best_lora_sd); model.load_state_dict(msd, strict=False)
    if best_calib_sd is not None:
        calib.load_state_dict(best_calib_sd, strict=True)

    # 最终评估（mmol/L）
    class Wrapped(nn.Module):
        def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
        def forward(self, x): return self.c(self.m(x))
    wrapped = Wrapped(model, calib).to(device)
    m_val, yv, pv = evaluate(wrapped, dl_va, device)
    m_tst, yt, pt = evaluate(wrapped, dl_te, device)

    if SAVE_LORA_WEIGHTS and best_lora_sd is not None:
        torch.save(best_lora_sd, os.path.join(OUT_DIR, f"lora_{pid}_r{lora_rank}.pt"))
        torch.save(best_calib_sd, os.path.join(OUT_DIR, f"affine_{pid}.pt"))

    hp = {"rank": lora_rank, "epochs": best_epoch if best_epoch>0 else epochs,
          "patience": patience, "mu": mu, "sigma": sigma, "lr": lr,
          "slice_focus": slice_focus, "best_score": best_score,
          "w_low": W_LOW, "w_high": W_HIGH, "w_meal": W_MEAL, "w_bolus": W_BOLUS, "w_night": W_NIGHT,
          "lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B}
    return m_val, m_tst, (yv, pv), (yt, pt), hp

# ================== 训练（带长尾网格 + r=0对照） ==================

def train_one_patient(model_base_sd: Dict[str, torch.Tensor],
                      backbone_cfg: Dict,
                      Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                      pid: str, device: torch.device):
    pid_int = norm_pid_to_int(pid)
    is_grid = pid_int in GRID_PIDS

    # 先跑 r=0 对照（仅仿射）
    mv_r0, mt_r0, (yv_r0, pv_r0), (yt_r0, pt_r0), hp_r0 = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm, pid, device,
        lora_rank=0, epochs=R0_EPOCHS, patience=R0_PATIENCE, lr=LR, slice_focus=False
    )

    if not is_grid:
        mv, mt, (yv, pv), (yt, pt), hp = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm, pid, device,
            lora_rank=8, epochs=GLOBAL_EPOCHS, patience=GLOBAL_PATIENCE,
            lr=LR, slice_focus=False
        )
        return (mv, mt, (yv, pv), (yt, pt), hp, mv_r0, mt_r0)

    # 长尾：网格 r∈{8,12,16,24,32} + 长训练 + 分段早停
    best_pack = None; best_sel = float("inf")
    for r in GRID_RANKS:
        mv, mt, (yv, pv), (yt, pt), hp = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm, pid, device,
            lora_rank=r, epochs=GRID_MAX_EPOCHS, patience=GRID_PATIENCE,
            lr=LR_SLICE, slice_focus=True
        )
        sel = composite_val_score(mv)
        if sel < best_sel:
            best_sel = sel
            best_pack = (mv, mt, (yv, pv), (yt, pt), hp)
    mv, mt, (yv, pv), (yt, pt), hp = best_pack
    return (mv, mt, (yv, pv), (yt, pt), hp, mv_r0, mt_r0)

# ================== 主流程 ==================

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 清理 latest，避免历史坏值混入
    for p in [METRICS_JSON_LATEST, PREDS_CSV_LATEST]:
        if os.path.exists(p):
            try: os.remove(p)
            except: pass

    # 载入数据
    npz = np.load(NPZ_PATH, allow_pickle=True)
    Xtr, ytr, pid_tr = npz["X_train"], npz["y_train"], npz.get("pid_train", None)
    Xva, yva, pid_va = npz["X_val"],   npz["y_val"],   npz.get("pid_val",   None)
    Xte, yte, pid_te = npz["X_test"],  npz["y_test"],  npz.get("pid_test",  None)
    assert Xtr.shape[2] == 24, "通道数必须为24"
    assert pid_tr is not None and pid_va is not None and pid_te is not None, "需要 pid_* 三个键以进行逐患者微调"

    # 载入主干权重
    backbone_cfg = {"d_model": D_MODEL, "n_head": N_HEAD, "n_layer": N_LAYER, "ffn": FFN_DIM, "dropout": DROPOUT}
    model_base = Backbone(c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER, dim_ff=FFN_DIM, dropout=DROPOUT)
    sd = torch.load(BACKBONE_CKPT, map_location="cpu")
    model_base.load_state_dict(sd, strict=True)
    base_sd = model_base.state_dict()

    # 患者列表（可按白名单过滤）
    all_pids = sorted(set(pid_tr.tolist()) | set(pid_va.tolist()) | set(pid_te.tolist()), key=lambda x: norm_pid_to_int(x))
    if EVAL_PID_WHITELIST is not None:
        allow = set([str(x) for x in EVAL_PID_WHITELIST] + [str(int(x)) for x in EVAL_PID_WHITELIST])
        pids = [p for p in all_pids if (str(p) in allow or str(norm_pid_to_int(p)) in allow)]
    else:
        pids = all_pids

    metrics = {
        "cfg": {
            "seed": SEED, "batch_size": BATCH_SIZE,
            "lr": LR, "lr_slice": LR_SLICE, "wd": WEIGHT_DECAY, "clip_norm": CLIP_NORM,
            "global_epochs": GLOBAL_EPOCHS, "global_patience": GLOBAL_PATIENCE,
            "grid": {"pids": list(GRID_PIDS), "ranks": GRID_RANKS, "max_epochs": GRID_MAX_EPOCHS,
                     "patience": GRID_PATIENCE, "slice_patience": SLICE_PATIENCE,
                     "min_epochs": MIN_EPOCHS_PER_PID},
            "backbone": backbone_cfg,
            "weights": {"low": W_LOW, "high": W_HIGH, "meal": W_MEAL, "bolus": W_BOLUS, "night": W_NIGHT},
            "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
            "run_id": RUN_ID
        },
        "per_patient": {},
        "aggregate": {}
    }
    rows_csv: List[dict] = []

    # 逐患者训练
    for pid in pids:
        mtr = (pid_tr == pid); mva = (pid_va == pid); mte = (pid_te == pid)
        if mtr.sum() == 0 or mva.sum() == 0 or mte.sum() == 0:
            continue

        (mv, mt, (yv, pv), (yt, pt), hp, mv_r0, mt_r0) = train_one_patient(
            base_sd, backbone_cfg,
            Xtr[mtr], ytr[mtr], Xva[mva], yva[mva], Xte[mte], yte[mte],
            pid=str(pid), device=device
        )

        metrics["per_patient"][str(pid)] = {
            "N": {"train": int(mtr.sum()), "val": int(mva.sum()), "test": int(mte.sum())},
            "hparams": hp,
            "val": mv, "test": mt,
            "r0_val": mv_r0, "r0_test": mt_r0
        }

        rows_csv += [{"pid": str(pid), "split": "val",  "y_true": float(a), "y_pred": float(b)} for a, b in zip(yv, pv)]
        rows_csv += [{"pid": str(pid), "split": "test", "y_true": float(a), "y_pred": float(b)} for a, b in zip(yt, pt)]

    # 聚合（micro：样本级；macro：先按人overall再平均）
    def aggregate_from_rows(rows, split):
        y = np.array([r["y_true"] for r in rows if r["split"] == split], dtype=np.float32)
        p = np.array([r["y_pred"] for r in rows if r["split"] == split], dtype=np.float32)
        return {"overall": {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}}

    metrics["aggregate"]["val_micro"]  = aggregate_from_rows(rows_csv, "val")
    metrics["aggregate"]["test_micro"] = aggregate_from_rows(rows_csv, "test")

    def macro_avg(per_patient: Dict, split: str):
        ms = []
        for _, rec in per_patient.items():
            if split in rec and "overall" in rec[split]:
                ms.append(rec[split]["overall"])
        if not ms: return {}
        keys = ms[0].keys()
        out = {k: float(np.mean([m[k] for m in ms if k in m])) for k in keys}
        return {"overall": out}

    metrics["aggregate"]["val_macro"]  = macro_avg(metrics["per_patient"], "val")
    metrics["aggregate"]["test_macro"] = macro_avg(metrics["per_patient"], "test")

    # 落盘
    import pandas as pd
    pd.DataFrame(rows_csv).to_csv(PREDS_CSV, index=False)
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved:", METRICS_JSON)
    print("Saved:", PREDS_CSV)

    # 同步 latest
    shutil.copyfile(METRICS_JSON, METRICS_JSON_LATEST)
    shutil.copyfile(PREDS_CSV, PREDS_CSV_LATEST)
    print("Also wrote latest symlinks:", METRICS_JSON_LATEST, PREDS_CSV_LATEST)

if __name__ == "__main__":
    main()
