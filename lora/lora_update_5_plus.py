#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA 个体微调 — v5_plus（稳健增强版）
============================================================
在 v5 的基础上做最小但有效的增强：
1) EMA（对 LoRA + bias + 校准头做指数滑动平均，评估时使用 EMA 权重）；
2) 事件权重退火（前强后弱）：W_MEAL 0.25→0.20, W_BOLUS 0.40→0.30；
3) 高 BG 斜率先验：当批次高 BG 样本多时，轻推 a≥1，缓解高端压缩；
4) 非长尾患者“rank 回补” r=8→（若增益<0.005）→r=12；
5) 注意力 out_proj 的 LoRA 注入提供保险开关，默认关闭以兼容 PyTorch>=2.1；
6) preds_lora.csv 增加列：meal_proxy, bolus_proxy, hour，便于切片诊断；
7) 维持 v5 的选优口径（0.5*overall + 0.15*post_bolus + 0.35*night）与损失口径。

使用：
python lora_update5_plus.py
输出目录：./lora_update5_plus
"""
import math
import os, json, time, math, random, shutil
from typing import Dict, Tuple, List, Iterable
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ================== 路径与全局 ==================
NPZ_PATH      = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
BACKBONE_CKPT = "./backbone/backbone_best.pt"
OUT_DIR       = "./lora_update5_plus"
os.makedirs(OUT_DIR, exist_ok=True)
RUN_ID = time.strftime("%Y%m%d-%H%M%S")
METRICS_JSON = os.path.join(OUT_DIR, f"metrics_lora_{RUN_ID}.json")
PREDS_CSV    = os.path.join(OUT_DIR, f"preds_lora_{RUN_ID}.csv")
METRICS_JSON_LATEST = os.path.join(OUT_DIR, "metrics_lora.json")
PREDS_CSV_LATEST    = os.path.join(OUT_DIR, "preds_lora.csv")

# 训练超参（与 v5 对齐为主）
SEED = 42
BATCH_SIZE = 512
GLOBAL_EPOCHS   = 30
GLOBAL_PATIENCE = 5
LR = 3e-4
WEIGHT_DECAY = 0.0
CLIP_NORM = 1.0
USE_AMP = True
CLIP_PRED = (2.0, 25.0)
SAVE_LORA_WEIGHTS = True

# LoRA 与模型
D_MODEL = 64
N_HEAD  = 4
N_LAYER = 4
FFN_DIM = 256
DROPOUT = 0.1
LORA_ALPHA = 16
LORA_DROPOUT = 0.05
ATTN_OUTPROJ_LORA = False  # 保险开关：默认 False 以兼容 torch>=2.1（避免 .weight 访问错误）

# 评估切片
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)
LOW_THR, HIGH_THR = 3.9, 13.9

# 训练权重（退火目标）
WEIGHT_ANNEAL = True
W_LOW   = 0.6
W_HIGH  = 0.5
W_MEAL_MAX,  W_MEAL_MIN  = 0.25, 0.20
W_BOLUS_MAX, W_BOLUS_MIN = 0.40, 0.30
W_NIGHT = 0.2

# 校准正则（单段仿射）
LAMBDA_A = 0.02
LAMBDA_B = 0.02
REG_A_HI = 0.01  # 高 BG 斜率先验强度（建议 0.008~0.02）

# r=0 对照与 rank 回补
R0_EPOCHS   = 12
R0_PATIENCE = 3
R0_LR       = LR
DELTA_THRESHOLD = 0.005  # 与 r=0 的改进阈值（不足则回补更高 rank）
DEFAULT_RANK = 8
BACKUP_RANK  = 12
GRID_PIDS = {5, 21}  # 长尾名单可按需调整；这类仍用 v5 的网格/长训（可扩展）

# =============== 工具 ===============
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def norm_pid_to_int(pid) -> int:
    s = str(pid); d = "".join([c for c in s if c.isdigit()])
    return int(d) if d else -1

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

# =============== 数据集 ===============
class NPZWindowDataset(Dataset):
    def __init__(self, X, y_std=None, y_mm=None, pid=None, t=None):
        self.X = X.astype(np.float32)
        self.y_std = None if y_std is None else y_std.astype(np.float32)
        self.y_mm  = None if y_mm  is None else y_mm.astype(np.float32)
        self.pid = pid; self.t = t
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        item = {"X": self.X[idx]}
        if self.y_std is not None: item["y_std"] = self.y_std[idx]
        if self.y_mm  is not None: item["y_mm"]  = self.y_mm[idx]
        if self.pid is not None: item["pid"] = self.pid[idx]
        if self.t   is not None: item["t"]   = self.t[idx]
        return item

# =============== 模型 ===============
class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 24):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x):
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
        self.head = nn.Linear(d_model, 1)
    def forward(self, x):
        h = self.proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = h.mean(dim=1) if self.pool == "mean" else h[:, -1, :]
        return self.head(h).squeeze(-1)

# ---------- LoRA ----------

class LoRAAdapter(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super(LoRAAdapter, self).__init__()
        assert isinstance(linear, nn.Linear)
        self.linear = linear
        for p in self.linear.parameters():
            p.requires_grad = False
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
        # 暴露 weight/bias 属性，兼容调用
        self.weight = self.linear.weight
        self.bias   = self.linear.bias

    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None:
            return out
        if self.lora_A.weight.device != x.device:
            self.lora_A.to(x.device)
            self.lora_B.to(x.device)
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features



def inject_lora_into_backbone(model: Backbone, r: int, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, attn_outproj: bool = ATTN_OUTPROJ_LORA):
    """默认仅在 proj + FFN 注入 LoRA；如需也注入注意力 out_proj，设置 attn_outproj=True。
    为兼容 PyTorch>=2.1，建议保持 False（Transformer.forward 会直接访问 .weight/.bias）。"""
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    def _to_dev(m):
        m.to(model_device); return m
    # 输入投影
    model.proj = _to_dev(LoRAAdapter(model.proj, r, alpha, dropout))
    # 编码器 FFN
    for layer in model.encoder.layers:
        layer.linear1 = _to_dev(LoRAAdapter(layer.linear1, r, alpha, dropout))
        layer.linear2 = _to_dev(LoRAAdapter(layer.linear2, r, alpha, dropout))
        if attn_outproj:
            # 警告：某些 torch 版本会在 MHA.forward 里直接访问 .weight/.bias
            layer.self_attn.out_proj = _to_dev(LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout))
    # 冻结回归头权重，仅训练 bias（BitFit）
    for p in model.head.parameters(): p.requires_grad = False
    return model

# BitFit（仅解冻最后层 LN bias 与 head.bias）
def enable_bitfit_biases(model: Backbone) -> List[Tuple[str, torch.nn.Parameter]]:
    trained = []
    if getattr(model.head, "bias", None) is not None:
        model.head.bias.requires_grad = True; trained.append(("head.bias", model.head.bias))
    if hasattr(model.encoder, "layers") and len(model.encoder.layers) > 0:
        last = model.encoder.layers[-1]
        for ln in ["norm1", "norm2"]:
            m = getattr(last, ln, None)
            if (m is not None) and getattr(m, "bias", None) is not None:
                m.bias.requires_grad = True; trained.append((f"encoder.layers[-1].{ln}.bias", m.bias))
    return trained

# ---------- 单段仿射校准 ----------
class Affine1D(nn.Module):
    def __init__(self):
        super().__init__(); self.a = nn.Parameter(torch.tensor(1.0)); self.b = nn.Parameter(torch.tensor(0.0))
    def forward(self, x): return self.a * x + self.b

# ---------- EMA ----------
class EMA:
    def __init__(self, named_params: Iterable[Tuple[str, torch.nn.Parameter]], decay: float = 0.995):
        self.decay = float(decay)
        self.shadow = {}
        for n, p in named_params:
            if p.requires_grad and p.data.dtype.is_floating_point:
                self.shadow[n] = p.data.detach().clone()
        self._backup = None
    def update(self, named_params: Iterable[Tuple[str, torch.nn.Parameter]]):
        for n, p in named_params:
            if n in self.shadow:
                self.shadow[n].mul_(self.decay).add_(p.data, alpha=1.0 - self.decay)
    def apply(self, module: nn.Module):
        self._backup = {}
        for n, p in module.named_parameters():
            if n in self.shadow:
                self._backup[n] = p.data.detach().clone()
                p.data.copy_(self.shadow[n])
    def restore(self, module: nn.Module):
        if self._backup is None: return
        for n, p in module.named_parameters():
            if n in self._backup:
                p.data.copy_(self._backup[n])
        self._backup = None

# =============== 评估与工具 ===============
@torch.no_grad()
def infer_batches(model, dl, device):
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    for batch in dl:
        X = batch["X"].to(device)
        y = batch.get("y_mm", batch.get("y")).cpu().numpy()
        pred = model(X).detach().cpu().numpy()
        ys.append(y); ps.append(pred)
        xm = batch["X"][:, -1, :].cpu().numpy()
        last_meal.append(xm[:, 18]); last_bolus.append(xm[:, 19])
        last_hsin.append(xm[:, 20]); last_hcos.append(xm[:, 21])
    y = np.concatenate(ys, 0); p = np.concatenate(ps, 0)
    if CLIP_PRED is not None: p = np.clip(p, CLIP_PRED[0], CLIP_PRED[1])
    meal = np.concatenate(last_meal, 0); bolus = np.concatenate(last_bolus, 0)
    hsin = np.concatenate(last_hsin, 0); hcos = np.concatenate(last_hcos, 0)
    hours = np.floor(atan2_to_hour(hsin, hcos)).astype(int)
    return y, p, meal, bolus, hours


def metrics_by_slices(y, p, meal, bolus, hours) -> Dict[str, Dict[str, float]]:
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
    n_mask = (hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])
    res["night"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if n_mask.any():
        res["night"] = {"MAE": mae(y[n_mask], p[n_mask]),
                        "RMSE": rmse(y[n_mask], p[n_mask]),
                        "R2": r2(y[n_mask], p[n_mask])}
    return res

@torch.no_grad()
def evaluate(model, dl, device, ema_obj: EMA = None):
    # 若提供 EMA，则评估时套用 shadow 参数
    if ema_obj is not None: ema_obj.apply(model)
    y, p, meal, bolus, hours = infer_batches(model, dl, device)
    m = metrics_by_slices(y, p, meal, bolus, hours)
    if ema_obj is not None: ema_obj.restore(model)
    return m, y, p, meal, bolus, hours

# 复合验证分数（与 v5 相同）
def composite_val_score(m: Dict[str, Dict[str, float]]) -> float:
    ov = m["overall"]["MAE"]; pb = m.get("post_bolus", {}).get("MAE", ov); nt = m.get("night", {}).get("MAE", ov)
    return 0.5*ov + 0.15*pb + 0.35*nt

# 退火函数

def cosine_anneal(start, end, t, T):
    if T <= 1: return end
    return end + 0.5*(start-end)*(1 + math.cos(math.pi * min(t,T)/T))

# =============== 训练（单配置） ===============

def train_patient_with_cfg(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                           Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                           pid: str, device: torch.device,
                           lora_rank: int, epochs: int, patience: int,
                           lr: float, slice_focus: bool):

    mu = float(np.mean(ytr_mm)); sigma = float(np.std(ytr_mm)); sigma = 1.0 if sigma <= 1e-6 else sigma
    ytr_std = (ytr_mm - mu) / sigma

    dl_tr = DataLoader(NPZWindowDataset(Xtr, y_std=ytr_std, y_mm=ytr_mm), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, y_mm=yva_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, y_mm=yte_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"], num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank)
    model.to(device)

    # 冻结全部；仅训练 LoRA + BitFit + 校准
    for p in model.parameters(): p.requires_grad = False
    lora_named = [(n,p) for n,p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)]
    for _, p in lora_named: p.requires_grad = True
    bias_named = enable_bitfit_biases(model)

    calib = Affine1D().to(device)

    opt = torch.optim.AdamW([
        {"params": [p for _,p in lora_named], "lr": lr,         "weight_decay": WEIGHT_DECAY},
        {"params": [p for _,p in bias_named], "lr": lr * 0.1,   "weight_decay": 0.0},
        {"params": calib.parameters(),        "lr": lr * 0.5,   "weight_decay": 0.0}
    ], weight_decay=0.0)

    crit = nn.SmoothL1Loss(beta=1.0, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))

    # Plateau 调度器（与 v5 一致）
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=1/3, patience=2, min_lr=1e-5)

    # EMA：LoRA + bias + calib
    ema = EMA(lora_named + bias_named + [(f"calib.{n}", p) for n,p in calib.named_parameters()], decay=0.995)

    best_score = float("inf"); best_lora_sd = None; best_calib_sd = None
    best_epoch = -1; no_improve = 0

    for epoch in range(1, epochs+1):
        model.train(); calib.train()
        # 权重退火（前强后弱）
        if WEIGHT_ANNEAL:
            w_meal  = cosine_anneal(W_MEAL_MAX,  W_MEAL_MIN,  epoch-1, epochs)
            w_bolus = cosine_anneal(W_BOLUS_MAX, W_BOLUS_MIN, epoch-1, epochs)
        else:
            w_meal, w_bolus = W_MEAL_MIN, W_BOLUS_MIN

        for batch_idx, batch in enumerate(dl_tr):
            X = batch["X"].to(device)
            y_std = batch["y_std"].to(device)
            y_mm  = batch["y_mm"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                base = model(X)            # mmol/L
                pred = calib(base)
                pred_std = (pred - mu) / float(sigma)
                loss_per = crit(pred_std, y_std)  # (B,)
                xm = X[:, -1, :]
                w = torch.ones_like(y_std)
                w = w + w_meal  * (xm[:, 18] > MEAL_TH).float()
                w = w + w_bolus * (xm[:, 19] > BOLUS_TH).float()
                hours = torch.atan2(xm[:,20], xm[:,21])
                hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
                w = w + W_NIGHT * ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()
                w = w + W_LOW   * (y_mm < LOW_THR).float()
                w = w + W_HIGH  * (y_mm >= HIGH_THR).float()

                # σ-中和 + 校准正则
                data_loss = (loss_per * (float(sigma) * w)).mean()
                reg_loss  = LAMBDA_A * (calib.a - 1.0)**2 + LAMBDA_B * (calib.b**2)
                # 高 BG 斜率先验：高 BG 样本越多，越鼓励 a≥1
                high_frac = (y_mm >= HIGH_THR).float().mean()
                reg_prior = REG_A_HI * torch.relu(1.0 - calib.a)**2 * high_frac
                loss = data_loss + reg_loss + reg_prior

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_([p for _,p in lora_named] + [p for _,p in bias_named] + list(calib.parameters()), CLIP_NORM)
            scaler.step(opt); scaler.update()

            # EMA 更新
            ema.update(lora_named + bias_named + [(f"calib.{n}", p) for n,p in calib.named_parameters()])

        # 验证（使用 EMA 权重评估）
        model.eval(); calib.eval()
        class Wrapped(nn.Module):
            def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
            def forward(self, x): return self.c(self.m(x))
        wrapped = Wrapped(model, calib).to(device)
        m_val, *_ = evaluate(wrapped, dl_va, device, ema_obj=ema)
        score = composite_val_score(m_val) if slice_focus else m_val["overall"]["MAE"]
        scheduler.step(score)

        # 早停
        if score + 1e-6 < best_score:
            best_score = score; best_epoch = epoch; no_improve = 0
            best_lora_sd  = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
            best_calib_sd = {k: v.detach().cpu() for k, v in calib.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience: break

    # 加载最佳
    if best_lora_sd is not None:
        msd = model.state_dict(); msd.update(best_lora_sd); model.load_state_dict(msd, strict=False)
    if best_calib_sd is not None:
        calib.load_state_dict(best_calib_sd, strict=True)

    # 最终评估（EMA）
    class Wrapped(nn.Module):
        def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
        def forward(self, x): return self.c(self.m(x))
    wrapped = Wrapped(model, calib).to(device)
    m_val, yv, pv, me_v, bo_v, hr_v = evaluate(wrapped, dl_va, device, ema_obj=ema)
    m_tst, yt, pt, me_t, bo_t, hr_t = evaluate(wrapped, dl_te, device, ema_obj=ema)

    if SAVE_LORA_WEIGHTS and best_lora_sd is not None:
        torch.save(best_lora_sd, os.path.join(OUT_DIR, f"lora_{pid}_r{lora_rank}.pt"))
        torch.save(best_calib_sd, os.path.join(OUT_DIR, f"affine_{pid}.pt"))

    hp = {"rank": lora_rank, "epochs": best_epoch if best_epoch>0 else epochs,
          "patience": patience, "mu": mu, "sigma": sigma, "lr": lr,
          "best_score": best_score, "anneal": WEIGHT_ANNEAL,
          "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                       "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT},
          "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B, "reg_a_hi": REG_A_HI},
          "ema": 0.995}
    preds_val = (yv, pv, me_v, bo_v, hr_v)
    preds_tst = (yt, pt, me_t, bo_t, hr_t)
    return m_val, m_tst, preds_val, preds_tst, hp

# =============== 训练（含 r=0 对照 + rank 回补 + 长尾网格占位） ===============

def train_one_patient(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                      Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                      pid: str, device: torch.device):
    pid_int = norm_pid_to_int(pid)
    is_grid = pid_int in GRID_PIDS

    # 先跑 r=0 对照（短训）
    mv_r0, mt_r0, *_ = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
        pid, device, lora_rank=0, epochs=R0_EPOCHS, patience=R0_PATIENCE, lr=R0_LR, slice_focus=False
    )

    if not is_grid:
        mv8, mt8, pv8, pt8, hp8 = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
            pid, device, lora_rank=DEFAULT_RANK, epochs=GLOBAL_EPOCHS, patience=GLOBAL_PATIENCE, lr=LR, slice_focus=False
        )
        margin = mv8["overall"]["MAE"] - mv_r0["overall"]["MAE"]
        if margin > -DELTA_THRESHOLD:
            mv, mt, pv, pt, hp = train_patient_with_cfg(
                model_base_sd, backbone_cfg,
                Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                pid, device, lora_rank=BACKUP_RANK, epochs=GLOBAL_EPOCHS, patience=GLOBAL_PATIENCE, lr=LR, slice_focus=False
            )
        else:
            mv, mt, pv, pt, hp = mv8, mt8, pv8, pt8, hp8
        return (mv, mt, pv, pt, hp, mv_r0, mt_r0)

    # 长尾：可扩展网格逻辑（此处保持与 v5 接近，按需补充）
    mv, mt, pv, pt, hp = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
        pid, device, lora_rank=DEFAULT_RANK, epochs=GLOBAL_EPOCHS, patience=GLOBAL_PATIENCE, lr=LR, slice_focus=False
    )
    return (mv, mt, pv, pt, hp, mv_r0, mt_r0)

# =============== 主流程 ===============

def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    for p in [METRICS_JSON_LATEST, PREDS_CSV_LATEST]:
        if os.path.exists(p):
            try: os.remove(p)
            except: pass

    npz = np.load(NPZ_PATH, allow_pickle=True)
    Xtr, ytr, pid_tr = npz["X_train"], npz["y_train"], npz.get("pid_train", None)
    Xva, yva, pid_va = npz["X_val"],   npz["y_val"],   npz.get("pid_val",   None)
    Xte, yte, pid_te = npz["X_test"],  npz["y_test"],  npz.get("pid_test",  None)
    assert Xtr.shape[2] == 24, "输入通道应为24"
    assert pid_tr is not None and pid_va is not None and pid_te is not None, "需要 pid_* 以逐患者训练"

    backbone_cfg = {"d_model": D_MODEL, "n_head": N_HEAD, "n_layer": N_LAYER, "ffn": FFN_DIM, "dropout": DROPOUT}
    base = Backbone(c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER, dim_ff=FFN_DIM, dropout=DROPOUT)
    sd = torch.load(BACKBONE_CKPT, map_location="cpu"); base.load_state_dict(sd, strict=True)
    base_sd = base.state_dict()

    # 患者列表
    all_pids = sorted(set(pid_tr.tolist()) | set(pid_va.tolist()) | set(pid_te.tolist()), key=lambda x: norm_pid_to_int(x))
    pids = all_pids

    metrics = {"cfg": {
                    "seed": SEED, "batch_size": BATCH_SIZE, "lr": LR, "wd": WEIGHT_DECAY,
                    "clip_norm": CLIP_NORM, "epochs": GLOBAL_EPOCHS, "patience": GLOBAL_PATIENCE,
                    "backbone": backbone_cfg,
                    "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                                 "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT, "anneal": WEIGHT_ANNEAL},
                    "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B, "reg_a_hi": REG_A_HI},
                    "ema": 0.995, "attn_outproj_lora": ATTN_OUTPROJ_LORA,
                    "rank": {"default": DEFAULT_RANK, "backup": BACKUP_RANK, "delta": DELTA_THRESHOLD}
                },
               "per_patient": {}, "aggregate": {}}

    rows_csv: List[dict] = []

    for pid in pids:
        mtr = (pid_tr == pid); mva = (pid_va == pid); mte = (pid_te == pid)
        if mtr.sum()==0 or mva.sum()==0 or mte.sum()==0: continue
        (mv, mt, (yv,pv,me_v,bo_v,hr_v), (yt,pt,me_t,bo_t,hr_t), hp, mv_r0, mt_r0) = (*train_one_patient(
            base_sd, backbone_cfg,
            Xtr[mtr], ytr[mtr], Xva[mva], yva[mva], Xte[mte], yte[mte],
            pid=str(pid), device=device
        ),)

        metrics["per_patient"][str(pid)] = {
            "N": {"train": int(mtr.sum()), "val": int(mva.sum()), "test": int(mte.sum())},
            "hparams": hp, "val": mv, "test": mt, "r0_val": mv_r0, "r0_test": mt_r0
        }

        rows_csv += [{"pid": str(pid), "split": "val",  "y_true": float(a), "y_pred": float(b),
                      "meal_proxy": float(m), "bolus_proxy": float(k), "hour": int(h)}
                     for a,b,m,k,h in zip(yv,pv,me_v,bo_v,hr_v)]
        rows_csv += [{"pid": str(pid), "split": "test", "y_true": float(a), "y_pred": float(b),
                      "meal_proxy": float(m), "bolus_proxy": float(k), "hour": int(h)}
                     for a,b,m,k,h in zip(yt,pt,me_t,bo_t,hr_t)]

    # 聚合
    def aggregate(rows, split):
        y = np.array([r["y_true"] for r in rows if r["split"]==split], dtype=np.float32)
        p = np.array([r["y_pred"] for r in rows if r["split"]==split], dtype=np.float32)
        return {"overall": {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}}

    metrics["aggregate"]["val_micro"]  = aggregate(rows_csv, "val")
    metrics["aggregate"]["test_micro"] = aggregate(rows_csv, "test")

    def macro_avg(per_patient: Dict, split: str):
        ms = [rec[split]["overall"] for rec in per_patient.values() if (split in rec and "overall" in rec[split])]
        if not ms: return {}
        keys = ms[0].keys(); out = {k: float(np.mean([m[k] for m in ms if k in m])) for k in keys}
        return {"overall": out}

    metrics["aggregate"]["val_macro"]  = macro_avg(metrics["per_patient"], "val")
    metrics["aggregate"]["test_macro"] = macro_avg(metrics["per_patient"], "test")

    # 落盘
    import pandas as pd
    pd.DataFrame(rows_csv).to_csv(PREDS_CSV, index=False)
    with open(METRICS_JSON, "w") as f: json.dump(metrics, f, indent=2)
    print("Saved:", METRICS_JSON); print("Saved:", PREDS_CSV)

    shutil.copyfile(METRICS_JSON, METRICS_JSON_LATEST)
    shutil.copyfile(PREDS_CSV, PREDS_CSV_LATEST)
    print("Also wrote latest:", METRICS_JSON_LATEST, PREDS_CSV_LATEST)

if __name__ == "__main__":
    main()
