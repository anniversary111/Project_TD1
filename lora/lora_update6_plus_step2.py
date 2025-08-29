#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA 个体微调 — v6_plus_step2（稳态修复版）
=========================================
基于 step1 的回退诊断，做以下改动以“止跌并争取超过 v6_plus”：
1) 默认关闭 self_attn.out_proj 的 LoRA 注入（仅在证据充分时、按患者条件开启）
2) 非长尾患者的 rank 上限回到 16（降低不必要的自由度）
3) 早停稳定：加入 MIN_EPOCHS 与 EARLYSTOP_MIN_DELTA，避免 best_epoch=1 的欠拟合
4) 餐后差分损失：降权并对 val 餐后事件少的患者自动禁用（门控）
5) 校准层 (a,b)：warm-start 后若 b 接近边界或样本少则冻结，并收紧 b 的范围
6) 其余：保留 step1 的 LoRA 参数组 weight decay、BitFit last_k=2、EMA、切片评估等

用法：
    python lora_update6_plus_step2.py
"""

import os, json, time, math, random, shutil
from typing import Dict, Tuple, List, Iterable
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ================== 路径与全局 ==================
NPZ_PATH      = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
BACKBONE_CKPT = "./backbone/backbone_best.pt"
OUT_DIR       = "./lora_update6_plus_step2"
os.makedirs(OUT_DIR, exist_ok=True)
RUN_ID = time.strftime("%Y%m%d-%H%M%S")
METRICS_JSON = os.path.join(OUT_DIR, f"metrics_lora_{RUN_ID}.json")
PREDS_CSV    = os.path.join(OUT_DIR, f"preds_lora_{RUN_ID}.csv")
METRICS_JSON_LATEST = os.path.join(OUT_DIR, "metrics_lora.json")
PREDS_CSV_LATEST    = os.path.join(OUT_DIR, "preds_lora.csv")
RESULTS_JSON        = os.path.join(OUT_DIR, f"results_rank_{RUN_ID}.json")

# 训练超参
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
# step2：默认关闭 out_proj LoRA（仅在证据充分时，按患者启用）
ATTN_OUTPROJ_LORA = False

# 评估切片
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)
LOW_THR, HIGH_THR = 3.9, 13.9

# 事件/极值权重（支持退火）
WEIGHT_ANNEAL = True
W_LOW   = 0.6
W_HIGH  = 0.5
W_MEAL_MAX,  W_MEAL_MIN  = 0.25, 0.20
W_BOLUS_MAX, W_BOLUS_MIN = 0.55, 0.40
W_NIGHT = 0.2

# 校准正则（单段仿射）
LAMBDA_A = 0.02
LAMBDA_B = 0.02

# r=0 对照（短训）
R0_EPOCHS   = 12
R0_PATIENCE = 3
R0_LR       = LR

# 动态 rank 筛（短训阶段）
RANK_SCREEN   = [8, 16, 32]
SCREEN_EPOCHS = 12
SCREEN_PATIENCE = 3
DELTA_THRESHOLD = 0.005

# 最终长训
FINAL_EPOCHS   = GLOBAL_EPOCHS
FINAL_PATIENCE = GLOBAL_PATIENCE

# v6_plus：长尾识别与 Rank 约束
LONGTAIL_N_TRAIN_THR = 4000
R0_MAE_LONGTAIL      = 1.05
LONGTAIL_IMPROVE_GAP_THR = 0.010
NONLONG_DELTA_TARGET = 0.008
LONGTAIL_DELTA_TARGET = 0.005
# step2：恢复非长尾上限=16
RANK_CAP_NON_LONGTAIL = 16

# 事件差分损失（step2：餐后降权+门控）
BOLUS_DIFF_LAMBDA = 0.20
BOLUS_DIFF_MARGIN = 0.05
MEAL_DIFF_LAMBDA  = 0.05     # step2：从 0.12 降至 0.05
MEAL_DIFF_MARGIN  = 0.03
MEAL_DIFF_MIN_EVENTS = 30    # val 餐后事件数门控阈值

# 早停稳定器（step2 新增）
MIN_EPOCHS = 3
EARLYSTOP_MIN_DELTA = 1e-3

# ================== 工具 ==================
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

def norm_pid_to_int(pid) -> int:
    s = str(pid); d = "".join([c for c in s if c.isdigit()])
    return int(d) if d else -1

def atan2_to_hour(sin_val: np.ndarray, cos_val: np.ndarray) -> np.ndarray:
    ang = np.arctan2(sin_val, cos_val)  # atan2(y=sin, x=cos)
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
    def __init__(self, X, y_std=None, y_mm=None, pid=None, t=None):
        self.X = X.astype(np.float32)
        self.y_std = None if y_std is None else y_std.astype(np.float32)
        # 修复：y_mm 赋值逻辑
        self.y_mm  = None if y_mm  is None else y_mm.astype(np.float32)
        self.pid = pid
        self.t   = t
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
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
        self.weight = self.linear.weight
        self.bias   = self.linear.bias
    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None:
            return out
        if self.lora_A.weight.device != x.device:
            self.lora_A.to(x.device); self.lora_B.to(x.device)
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

def inject_lora_into_backbone(model: Backbone, r: int, alpha=LORA_ALPHA, dropout=LORA_DROPOUT,
                              attn_outproj: bool = ATTN_OUTPROJ_LORA):
    # 与模型设备对齐
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    def _to_dev(m): m.to(model_device); return m
    # 输入投影 + FFN 注入 LoRA
    model.proj = _to_dev(LoRAAdapter(model.proj, r, alpha, dropout))
    for layer in model.encoder.layers:
        layer.linear1 = _to_dev(LoRAAdapter(layer.linear1, r, alpha, dropout))
        layer.linear2 = _to_dev(LoRAAdapter(layer.linear2, r, alpha, dropout))
        if attn_outproj:
            layer.self_attn.out_proj = _to_dev(LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout))
    # 回归头仅训练 bias（BitFit）
    for p in model.head.parameters(): p.requires_grad = False
    return model

# BitFit：解冻最后 K 层 LN.bias + head.bias
def enable_bitfit_biases(model: Backbone, last_k: int = 2) -> List[Tuple[str, torch.nn.Parameter]]:
    trained = []
    if getattr(model.head, "bias", None) is not None:
        model.head.bias.requires_grad = True; trained.append(("head.bias", model.head.bias))
    if hasattr(model.encoder, "layers") and len(model.encoder.layers) > 0:
        L = len(model.encoder.layers)
        for li in range(max(0, L - last_k), L):
            layer = model.encoder.layers[li]
            for ln in ["norm1", "norm2"]:
                m = getattr(layer, ln, None)
                if (m is not None) and getattr(m, "bias", None) is not None:
                    m.bias.requires_grad = True
                    trained.append((f"encoder.layers[{li}].{ln}.bias", m.bias))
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
    return y, p, meal, bolus, hsin, hcos

def _safe_val(x, default):
    return x if (x is not None and np.isfinite(x)) else default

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
def evaluate(model, dl, device, ema_obj: 'EMA' = None):
    if ema_obj is not None: ema_obj.apply(model)
    y, p, meal, bolus, hsin, hcos = infer_batches(model, dl, device)
    m = metrics_by_slices(y, p, meal, bolus, hsin, hcos)
    if ema_obj is not None: ema_obj.restore(model)
    return m, y, p, meal, bolus, atan2_to_hour(hsin, hcos)

# v6_plus：更看重 post_bolus 的复合口径
def composite_val_score(m: Dict[str, Dict[str, float]]) -> float:
    ov = m["overall"]["MAE"]
    pb = _safe_val(m.get("post_bolus", {}).get("MAE", ov), ov)
    nt = _safe_val(m.get("night", {}).get("MAE", ov), ov)
    return 0.45*ov + 0.30*pb + 0.25*nt

def cosine_anneal(start, end, t, T):
    if T <= 1: return end
    return end + 0.5*(start-end)*(1 + math.cos(math.pi * min(t,T)/T))

# =============== 训练（单配置） ===============
def train_patient_with_cfg(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                           Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                           pid: str, device: torch.device,
                           lora_rank: int, epochs: int, patience: int,
                           lr: float, slice_focus: bool, screen_mode: bool=False,
                           attn_outproj: bool = ATTN_OUTPROJ_LORA):

    mu = float(np.mean(ytr_mm)); sigma = float(np.std(ytr_mm)); sigma = 1.0 if sigma <= 1e-6 else sigma
    ytr_std = (ytr_mm - mu) / sigma

    dl_tr = DataLoader(NPZWindowDataset(Xtr, y_std=ytr_std, y_mm=ytr_mm), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, y_mm=yva_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, y_mm=yte_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 根据 val 的餐后事件量做门控
    val_meal_events = int((Xva[:, -1, 18] > MEAL_TH).sum())
    eff_meal_lambda = MEAL_DIFF_LAMBDA if val_meal_events >= MEAL_DIFF_MIN_EVENTS else 0.0
    if eff_meal_lambda == 0.0:
        print(f"[gate] {pid}: val post_meal events={val_meal_events} < {MEAL_DIFF_MIN_EVENTS}, disable meal_diff.")

    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"], num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank, attn_outproj=attn_outproj)
    model.to(device)

    # 冻结全部；仅训练 LoRA + BitFit + 校准
    for p in model.parameters(): p.requires_grad = False
    lora_named = [(n,p) for n,p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)]
    for _, p in lora_named: p.requires_grad = True
    bias_named = enable_bitfit_biases(model, last_k=2)

    calib = Affine1D().to(device)

    # 优化器（LoRA 组开启轻量 weight decay）
    opt = torch.optim.AdamW([
        {"params": [p for _,p in lora_named], "lr": lr,         "weight_decay": 1e-4},
        {"params": [p for _,p in bias_named], "lr": lr * 0.1,   "weight_decay": 0.0},
        {"params": calib.parameters(),        "lr": lr * 0.5,   "weight_decay": 0.0}
    ], weight_decay=0.0)

    crit = nn.SmoothL1Loss(beta=1.0, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=1/3, patience=2, min_lr=1e-5)

    # EMA：LoRA + bias + calib
    ema = EMA(lora_named + bias_named + [(f"calib.{n}", p) for n,p in calib.named_parameters()], decay=0.995)

    best_score = float("inf"); best_lora_sd = None; best_calib_sd = None
    best_epoch = -1; no_improve = 0

    # 预热仿射
    @torch.no_grad()
    def warm_start():
        model.eval()
        idx = np.arange(len(Xtr))
        if len(idx) > 6000: np.random.shuffle(idx); idx = idx[:6000]
        xs = torch.from_numpy(Xtr[idx]).to(device)
        base_list = []
        for i in range(0, xs.size(0), 2048):
            base_list.append(model(xs[i:i+2048]).detach().cpu().numpy())
        base = np.concatenate(base_list, 0).astype(np.float64)
        y = ytr_mm[idx].astype(np.float64)
        mx, my = base.mean(), y.mean()
        varx = np.var(base) + 1e-6
        a = float(np.mean((base-mx)*(y-my)) / varx)
        b = float(my - a*mx)
        a = float(np.clip(a, 0.5, 1.5)); b = float(np.clip(b, -3.0, 3.0))
        calib.a.data.fill_(a); calib.b.data.fill_(b)
        print(f"[warm-start] {pid} r={lora_rank}: a={a:.3f}, b={b:.3f}")

    warm_start()

    # step2：若 b 接近边界或样本少，冻结 calib 并收紧 b 的范围
    freeze_calib = (abs(float(calib.b.data.item())) > 2.5) or (len(Xtr) < 4000)
    if freeze_calib:
        for p in calib.parameters():
            p.requires_grad = False
        calib.b.data.clamp_(-1.5, 1.5)
        print(f"[calib] {pid}: freeze calib (a,b), b={float(calib.b.data.item()):.3f}")

    for epoch in range(1, epochs+1):
        model.train(); calib.train()
        # 权重退火（前强后弱）
        if WEIGHT_ANNEAL and not screen_mode:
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
                base = model(X)
                pred = calib(base)
                pred_std = (pred - mu) / float(sigma)
                loss_per = crit(pred_std, y_std)

                # 样本加权
                xm = X[:, -1, :]
                w = torch.ones_like(y_std)
                w = w + w_meal  * (xm[:, 18] > MEAL_TH).float()
                w = w + w_bolus * (xm[:, 19] > BOLUS_TH).float()
                hours = torch.atan2(xm[:,20], xm[:,21])  # atan2(sin, cos)
                hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
                w = w + W_NIGHT * ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()
                w = w + W_LOW   * (y_mm < LOW_THR).float()
                w = w + W_HIGH  * (y_mm >= HIGH_THR).float()

                data_loss = (loss_per * (float(sigma) * w)).mean()
                # 仿射正则
                reg_loss  = LAMBDA_A * (calib.a - 1.0)**2 + LAMBDA_B * (calib.b**2)

                # 事件差分损失（bolus + meal[门控]）
                err_mm = torch.abs(pred - y_mm)

                # bolus 差分
                m_b  = (xm[:, 19] > BOLUS_TH)
                m_nb = ~m_b
                if m_b.any() and m_nb.any():
                    mae_b  = err_mm[m_b].mean()
                    mae_nb = err_mm[m_nb].mean()
                    diff_b = torch.relu((mae_b - mae_nb) - BOLUS_DIFF_MARGIN)
                    diff_loss_bolus = BOLUS_DIFF_LAMBDA * diff_b
                else:
                    diff_loss_bolus = 0.0

                # meal 差分（门控/降权）
                m_m  = (xm[:, 18] > MEAL_TH)
                m_nm = ~m_m
                if eff_meal_lambda > 0.0 and m_m.any() and m_nm.any():
                    mae_m  = err_mm[m_m].mean()
                    mae_nm = err_mm[m_nm].mean()
                    diff_m = torch.relu((mae_m - mae_nm) - MEAL_DIFF_MARGIN)
                    diff_loss_meal = eff_meal_lambda * diff_m
                else:
                    diff_loss_meal = 0.0

                loss = data_loss + reg_loss + diff_loss_bolus + diff_loss_meal

            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_([p for _,p in lora_named] + [p for _,p in bias_named] + list(calib.parameters()), CLIP_NORM)
            scaler.step(opt); scaler.update()
            # EMA 更新
            ema.update(lora_named + bias_named + [(f"calib.{n}", p) for n,p in calib.named_parameters() if p.requires_grad])

        # 验证（EMA）
        model.eval(); calib.eval()
        class Wrapped(nn.Module):
            def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
            def forward(self, x): return self.c(self.m(x))
        wrapped = Wrapped(model, calib).to(device)
        m_val, *_ = evaluate(wrapped, dl_va, device, ema_obj=ema)
        score = composite_val_score(m_val) if slice_focus else m_val["overall"]["MAE"]
        scheduler.step(score)

        # 早停：加入 MIN_EPOCHS 与 EARLYSTOP_MIN_DELTA
        if score < best_score - EARLYSTOP_MIN_DELTA:
            best_score = score; best_epoch = epoch; no_improve = 0
            best_lora_sd  = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
            best_calib_sd = {k: v.detach().cpu() for k, v in calib.state_dict().items()}
        else:
            no_improve += 1
            if (epoch >= MIN_EPOCHS) and (no_improve >= patience):
                break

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
          "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
          "ema": 0.995,
          "loss": {"bolus_diff_lambda": BOLUS_DIFF_LAMBDA, "bolus_diff_margin": BOLUS_DIFF_MARGIN,
                   "meal_diff_lambda": eff_meal_lambda, "meal_diff_margin": MEAL_DIFF_MARGIN},
          "gates": {"val_meal_events": val_meal_events, "meal_diff_min_events": MEAL_DIFF_MIN_EVENTS},
          "attn_outproj": bool(attn_outproj),
          "earlystop": {"min_epochs": MIN_EPOCHS, "min_delta": EARLYSTOP_MIN_DELTA}}
    preds_val = (yv, pv, me_v, bo_v, hr_v)
    preds_tst = (yt, pt, me_t, bo_t, hr_t)
    return m_val, m_tst, preds_val, preds_tst, hp

# =============== 动态 rank 选择（核心） ===============
def dynamic_rank_training(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                          Xtr, ytr, Xva, yva, Xte, yte,
                          pid: str, device: torch.device):
    n_train = int(len(Xtr))

    # 1) r=0 对照（短训）
    mv_r0, mt_r0, *_ = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr, Xva, yva, Xte, yte,
        pid, device, lora_rank=0, epochs=R0_EPOCHS, patience=R0_PATIENCE, lr=R0_LR,
        slice_focus=False, screen_mode=True, attn_outproj=False
    )
    r0_mae = mv_r0["overall"]["MAE"]

    # 2) 预筛多 rank（短训）
    mae_by_rank: Dict[int, float] = {}
    screen_records = []
    for r in RANK_SCREEN:
        mv, *_ = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr, Xva, yva, Xte, yte,
            pid, device, lora_rank=r, epochs=SCREEN_EPOCHS, patience=SCREEN_PATIENCE, lr=LR,
            slice_focus=False, screen_mode=True, attn_outproj=False
        )
        score = float(mv["overall"]["MAE"])  # 用 overall MAE 作快速筛选
        mae_by_rank[r] = score
        screen_records.append({"rank": r, "val_mae": score})

    # 改进量
    imp8  = r0_mae - mae_by_rank.get(8,  1e9)
    imp16 = r0_mae - mae_by_rank.get(16, 1e9)
    imp32 = r0_mae - mae_by_rank.get(32, 1e9)

    # 长尾判别
    is_long_tail = (n_train < LONGTAIL_N_TRAIN_THR) \
        or (r0_mae > R0_MAE_LONGTAIL) \
        or ((imp32 - max(imp8, imp16)) > LONGTAIL_IMPROVE_GAP_THR)

    # 3) 选 rank + 最终长训
    if not is_long_tail:
        # 非长尾：选择达到 NONLONG_DELTA_TARGET 的最小 rank；并尊重上限=16
        if imp8 >= NONLONG_DELTA_TARGET:
            chosen_rank = 8
        elif imp16 >= NONLONG_DELTA_TARGET:
            chosen_rank = 16
        elif imp32 >= NONLONG_DELTA_TARGET:
            # 非长尾全局保护：cap=16
            chosen_rank = min(16, RANK_CAP_NON_LONGTAIL)
        else:
            chosen_rank = 8
    else:
        # 长尾：谁更好用谁；若整体改进仍不足，则给 32 再长训一轮
        best_rank = min(mae_by_rank, key=lambda r: mae_by_rank[r])
        chosen_rank = best_rank
        if max(imp8, imp16, imp32) < LONGTAIL_DELTA_TARGET:
            chosen_rank = 32

    # 仅在“样本足够多且 32 对其他 rank 有明显优势”时才开启 out_proj
    OUTPROJ_GAIN_THR = 0.010
    sorted_imps = sorted([imp8, imp16, imp32])
    enable_outproj = (n_train >= 8000) and ((sorted_imps[-1] - sorted_imps[-2]) > OUTPROJ_GAIN_THR) and (chosen_rank == 32)

    mv, mt, preds_val, preds_tst, hp = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr, Xva, yva, Xte, yte,
        pid, device, lora_rank=chosen_rank, epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE, lr=LR,
        slice_focus=True, screen_mode=False, attn_outproj=enable_outproj
    )

    # 返回 r0 以便外部存档/诊断
    return (mv, mt, preds_val, preds_tst,
            {"rank": chosen_rank, "is_long_tail": bool(is_long_tail), "n_train": n_train, "r0_mae": float(r0_mae),
             "screen": {"imp8": float(imp8), "imp16": float(imp16), "imp32": float(imp32)},
             "attn_outproj": bool(enable_outproj)},
            mv_r0, mt_r0, screen_records)

# =============== 主流程 ===============
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # 清理 latest
    for p in [METRICS_JSON_LATEST, PREDS_CSV_LATEST]:
        if os.path.exists(p):
            try: os.remove(p)
            except: pass

    # 载入数据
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
    
    # step2：仅处理目标患者（P22, P23, P07）
    target = {'P22', 'P23', 'P07'}
    all_pids = [pid for pid in all_pids if str(pid) in target]

    metrics = {"cfg": {
                    "seed": SEED, "batch_size": BATCH_SIZE, "lr": LR, "wd": WEIGHT_DECAY,
                    "clip_norm": CLIP_NORM, "screen_epochs": SCREEN_EPOCHS, "final_epochs": FINAL_EPOCHS,
                    "patience": {"screen": SCREEN_PATIENCE, "final": FINAL_PATIENCE, "r0": R0_PATIENCE},
                    "backbone": backbone_cfg,
                    "ranks": RANK_SCREEN, "delta_threshold": DELTA_THRESHOLD,
                    "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                                 "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT, "anneal": WEIGHT_ANNEAL},
                    "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
                    "ema": 0.995, "attn_outproj_lora_default": ATTN_OUTPROJ_LORA,
                    "v6_plus": {"rank_cap_non_longtail": RANK_CAP_NON_LONGTAIL,
                                 "longtail_n_train_thr": LONGTAIL_N_TRAIN_THR,
                                 "r0_mae_longtail": R0_MAE_LONGTAIL,
                                 "longtail_improve_gap_thr": LONGTAIL_IMPROVE_GAP_THR,
                                 "nonlong_delta_target": NONLONG_DELTA_TARGET,
                                 "longtail_delta_target": LONGTAIL_DELTA_TARGET,
                                 "bolus_diff_lambda": BOLUS_DIFF_LAMBDA,
                                 "bolus_diff_margin": BOLUS_DIFF_MARGIN,
                                 "meal_diff_lambda": MEAL_DIFF_LAMBDA,
                                 "meal_diff_margin": MEAL_DIFF_MARGIN,
                                 "meal_diff_min_events": MEAL_DIFF_MIN_EVENTS},
                    "earlystop": {"min_epochs": MIN_EPOCHS, "min_delta": EARLYSTOP_MIN_DELTA},
                    "run_id": RUN_ID
                },
               "per_patient": {}, "aggregate": {}}

    rows_csv: List[dict] = []
    results_rank = {}

    for pid in all_pids:
        mtr = (pid_tr == pid); mva = (pid_va == pid); mte = (pid_te == pid)
        if mtr.sum()==0 or mva.sum()==0 or mte.sum()==0: continue
        print(f"Training {pid}...")
        (mv, mt, (yv,pv,me_v,bo_v,hr_v), (yt,pt,me_t,bo_t,hr_t), hp, mv_r0, mt_r0, screen_records) = dynamic_rank_training(
            base_sd, backbone_cfg,
            Xtr[mtr], ytr[mtr], Xva[mva], yva[mva], Xte[mte], yte[mte],
            pid=str(pid), device=device
        )

        metrics["per_patient"][str(pid)] = {
            "N": {"train": int(mtr.sum()), "val": int(mva.sum()), "test": int(mte.sum())},
            "hparams": hp, "val": mv, "test": mt, "r0_val": mv_r0, "r0_test": mt_r0
        }
        results_rank[str(pid)] = {"screen": screen_records, "chosen_rank": int(hp["rank"]) if isinstance(hp.get("rank"), (int,float)) else hp.get("rank"),
                                   "is_long_tail": bool(hp.get("is_long_tail", False)),
                                   "attn_outproj": bool(hp.get("attn_outproj", False))}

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
    with open(RESULTS_JSON, "w") as f: json.dump(results_rank, f, indent=2)
    print("Saved:", METRICS_JSON); print("Saved:", PREDS_CSV); print("Saved:", RESULTS_JSON)

    shutil.copyfile(METRICS_JSON, METRICS_JSON_LATEST)
    shutil.copyfile(PREDS_CSV, PREDS_CSV_LATEST)
    print("Also wrote latest:", METRICS_JSON_LATEST, PREDS_CSV_LATEST)

if __name__ == "__main__":
    main()
