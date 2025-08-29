#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA 个体微调 — v6_plus_step6（四条补丁：A–D）
只改 rank 筛选与损失/验证门控，训练/评估/记录流程沿用 step5。

A. 长尾小验证不过度保守：is_long_tail & val_N≥70 & imp8≥0.02 时允许 r=8（覆盖 r=0 回退）
B. 止损阈值：预筛最佳稳健收益 <0.005 或 稳健分 > r0_val_mae−0.002 → r=0
C. 非长尾餐后正则分段：val_meal_events≥200 → meal_diff_lambda_base=0.06，否则 0.05（仍有 min_events 门槛）
D. 验证目标权重温和下调：val_bolus_events<200 → composite_val 由 (0.45,0.30,0.25) 改为 (0.55,0.20,0.25)
"""

import os, json, time, math, random, shutil, glob
from typing import Dict, Tuple, List, Iterable
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ================== 路径与全局 ==================
NPZ_PATH      = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
BACKBONE_CKPT = "./backbone/backbone_best.pt"
OUT_DIR       = "./step4/lora_update6_plus_step6"
os.makedirs(OUT_DIR, exist_ok=True)
RUN_ID = time.strftime("%Y%m%d-%H%M%S")
METRICS_JSON = os.path.join(OUT_DIR, f"metrics_lora_{RUN_ID}.json")
PREDS_CSV    = os.path.join(OUT_DIR, f"preds_lora_{RUN_ID}.csv")
METRICS_JSON_LATEST = os.path.join(OUT_DIR, "metrics_lora.json")
PREDS_CSV_LATEST    = os.path.join(OUT_DIR, "preds_lora.csv")
RESULTS_JSON        = os.path.join(OUT_DIR, f"results_rank_{RUN_ID}.json")

# 训练超参（沿用 step5）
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

# 模型/LoRA（沿用 step5）
D_MODEL = 64; N_HEAD = 4; N_LAYER = 4; FFN_DIM = 256; DROPOUT = 0.1
LORA_ALPHA = 16; LORA_DROPOUT = 0.05
ATTN_OUTPROJ_LORA = (os.environ.get("ATTN_OUTPROJ_LORA", "0") == "1")
DN_LORA = (os.environ.get("STAGEB_DN_LORA", "0") == "1")
SVD_INIT = (os.environ.get("STAGEB_SVD_INIT", "0") == "1")
HETERO_NLL = (os.environ.get("STAGEB_HETERO_NLL", "0") == "1")

# 切片阈值
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)
LOW_THR, HIGH_THR = 3.9, 13.9

# 加权与正则
WEIGHT_ANNEAL = True
W_LOW, W_HIGH = 0.6, 0.5
W_MEAL_MAX, W_MEAL_MIN  = 0.25, 0.20
W_BOLUS_MAX, W_BOLUS_MIN = 0.55, 0.40
W_NIGHT = 0.2
# Stage-B: optional override night weight for experiment
_wn = os.environ.get("STAGEB_W_NIGHT")
if _wn:
    try: W_NIGHT = float(_wn)
    except Exception: pass
LAMBDA_A, LAMBDA_B = 0.02, 0.02

# 以提升 RMSE/R² 的 MSE 混合项（全局与夜间专属），以及验证夜间权重
LAMBDA_MSE = float(os.environ.get("STAGEB_LAMBDA_MSE", "0.0"))
LAMBDA_NIGHT_MSE = float(os.environ.get("STAGEB_LAMBDA_NIGHT_MSE", "0.0"))
LAMBDA_NIGHT_BIAS = float(os.environ.get("STAGEB_LAMBDA_NIGHT_BIAS", "0.0"))
VAL_NIGHT_WEIGHT = float(os.environ.get("STAGEB_VAL_NIGHT_WEIGHT", "0.25"))
VAL_RMSE_WEIGHT = float(os.environ.get("STAGEB_VAL_RMSE_WEIGHT", "0.0"))
# 新增：验证目标加入 R2 权重
VAL_R2_WEIGHT = float(os.environ.get("STAGEB_VAL_R2_WEIGHT", "0.0"))
VAL_R2_WEIGHT = float(os.environ.get("STAGEB_VAL_R2_WEIGHT", "0.0"))
LAMBDA_COUPLE = float(os.environ.get("STAGEB_LAMBDA_COUPLE", "0.0"))
NLL_W = float(os.environ.get("STAGEB_NLL_W", "0.0"))
NIGHT_NLL_W = float(os.environ.get("STAGEB_NIGHT_NLL_W", "0.0"))
CALIB_B_LR_MULT = float(os.environ.get("STAGEB_CALIB_B_LR_MULT", "0.05"))
CALIB_B_WD = float(os.environ.get("STAGEB_CALIB_B_WD", "0.005"))

# r=0 对照短训
R0_EPOCHS, R0_PATIENCE, R0_LR = 12, 3, LR

# 预筛 rank
RANK_SCREEN   = [8, 16, 32]
# Stage-B: optional override ranks via env (e.g., "8,16" or "16")
_env_ranks = os.environ.get("STAGEB_RANKS")
if _env_ranks:
    try:
        RANK_SCREEN = [int(x) for x in _env_ranks.replace(";", ",").split(",") if x.strip()]
    except Exception:
        pass
SCREEN_EPOCHS = 12
SCREEN_PATIENCE = 3

# 小/极小验证集增强
SMALL_VAL_N = 200
SMALL_VAL_SCREEN_EPOCHS = 18
SMALL_VAL_SCREEN_PATIENCE = 5
TINY_VAL_N = 100
TINY_VAL_EPOCHS = 24
TINY_VAL_PATIENCE = 6

# 长训
FINAL_EPOCHS   = GLOBAL_EPOCHS
FINAL_PATIENCE = GLOBAL_PATIENCE
# Stage-B: optional override epochs/patience
_fe = os.environ.get("STAGEB_FINAL_EPOCHS"); _fp = os.environ.get("STAGEB_FINAL_PATIENCE")
if _fe:
    try: FINAL_EPOCHS = int(_fe)
    except Exception: pass
if _fp:
    try: FINAL_PATIENCE = int(_fp)
    except Exception: pass

# 长尾判定与非长尾上限
LONGTAIL_N_TRAIN_THR = 4000
R0_MAE_LONGTAIL      = 1.05
LONGTAIL_IMPROVE_GAP_THR = 0.010
RANK_CAP_NON_LONGTAIL = 16

# 目标改进阈值
NONLONG_DELTA_TARGET = 0.007
LONGTAIL_DELTA_TARGET = 0.005

"""Stage-A 兼容：可通过环境变量禁用餐后差分，只保留主损。
STAGEA_DISABLE_MEAL_DIFF=1 时强制 MEAL/BOLUS 差分为 0。
"""
# 事件差分损失（C：非长尾分段）
DISABLE_MEAL_DIFF_GLOBAL = os.environ.get("STAGEA_DISABLE_MEAL_DIFF", "0") == "1"
BOLUS_DIFF_LAMBDA = 0.0 if DISABLE_MEAL_DIFF_GLOBAL else 0.20
MEAL_DIFF_LAMBDA_BASE  = 0.0 if DISABLE_MEAL_DIFF_GLOBAL else 0.05   # 非长尾起点（事件≥200时会升至0.06）
BOLUS_DIFF_MARGIN = 0.0 if DISABLE_MEAL_DIFF_GLOBAL else 0.05
MEAL_DIFF_MARGIN  = 0.03
MEAL_DIFF_MIN_EVENTS = 30
MEAL_DIFF_MIN_EVENTS_LONGTAIL = 100
# Stage-B: optional raise min-events threshold (e.g., 120) via env
_md_min = os.environ.get("STAGEB_MEAL_DIFF_MIN_EVENTS")
if _md_min:
    try:
        MEAL_DIFF_MIN_EVENTS = int(_md_min)
        MEAL_DIFF_MIN_EVENTS_LONGTAIL = int(_md_min)
    except Exception:
        pass
DISABLE_MEAL_DIFF_FOR_LONGTAIL = True

# 早停稳定器
MIN_EPOCHS = 3
EARLYSTOP_MIN_DELTA = 1e-3

# 稳健 rank 窗口
STABLE_K_SMALL = 3
STABLE_K_LARGE = 5

# 黏着/胜者晋级/止损（A/B）
STICKINESS_EPS = 0.008
ABS_WIN_MARGIN_16_OVER_8 = 0.008
STOPLOSS_IMP_MIN = 0.005
STOPLOSS_VAL_BUFFER = 0.002
ALLOW_R8_MIN_VALN = 70
ALLOW_R8_MIN_IMP8 = 0.02

# 长尾高秩稳态
WD_LORA_LONGTAIL_HIGH = 2e-4
EMA_DECAY_LONGTAIL_HIGH = 0.997
EMA_DECAY_DEFAULT = 0.995
WD_LORA_DEFAULT = 1e-4
# Stage-B: optional override WD/EMA via env
_wd = os.environ.get("STAGEB_WD_LORA"); _ema = os.environ.get("STAGEB_EMA_DECAY")
if _wd:
    try: WD_LORA_DEFAULT = float(_wd)
    except Exception: pass
if _ema:
    try: EMA_DECAY_DEFAULT = float(_ema)
    except Exception: pass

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
    ang = np.arctan2(s_val:=sin_val, c_val:=cos_val)
    ang = np.where(ang < 0, ang + 2*np.pi, ang)
    return ang/(2*np.pi)*24.0

def rmse(y_true, y_pred): return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
def mae(y_true, y_pred):  return float(np.mean(np.abs(y_true - y_pred)))
def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

def stable_score_from_traj(scores: List[float], k: int) -> float:
    if not scores: return float("inf")
    if len(scores) < k: return float(np.min(scores))
    arr = np.array(scores, dtype=np.float64)
    c = np.convolve(arr, np.ones(k, dtype=np.float64)/k, mode="valid")
    return float(np.min(c[-k:]))

def find_prev_rank(pid: str) -> int | None:
    cand_dirs = [
        "./lora_update6_plus_step6",
        "./lora_update6_plus_step5",
        "./lora_update6_plus_step4",
        "./lora_update6_plus_step3",
        "./lora_update6_plus_step2",
        "./lora_update6_plus_step1",
        "./lora_update6_plus",
    ]
    files = []
    for d in cand_dirs:
        files += glob.glob(os.path.join(d, "results_rank_*.json"))
    if not files: return None
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    for fp in files:
        try:
            with open(fp, "r") as f: js = json.load(f)
            rec = js.get(str(pid))
            if isinstance(js, dict) and rec and ("chosen_rank" in rec):
                return int(rec["chosen_rank"])
        except Exception:
            continue
    return None

# ================== 数据集 & 模型（与 step5 保持） ==================
class NPZWindowDataset(Dataset):
    def __init__(self, X, y_std=None, y_mm=None, pid=None, t=None):
        self.X = X.astype(np.float32)
        self.y_std = None if y_std is None else y_std.astype(np.float32)
        self.y_mm  = y_mm.astype(np.float32) if y_mm is not None else None
        self.pid = pid; self.t = t
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        item = {"X": self.X[idx]}
        if self.y_std is not None: item["y_std"] = self.y_std[idx]
        if self.y_mm  is not None: item["y_mm"]  = self.y_mm[idx]
        if self.pid is not None: item["pid"] = self.pid[idx]
        if self.t   is not None: item["t"]   = self.t[idx]
        return item

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 24):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div); pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))
    def forward(self, x): return x + self.pe[:, :x.size(1), :]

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
        h = self.proj(x); h = self.pos(h); h = self.encoder(h)
        h = h.mean(dim=1) if self.pool == "mean" else h[:, -1, :]
        return self.head(h).squeeze(-1)

class LoRAAdapter(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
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
        self.weight = self.linear.weight; self.bias = self.linear.bias
    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None: return out
        if self.lora_A.weight.device != x.device:
            self.lora_A.to(x.device); self.lora_B.to(x.device)
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

def inject_lora_into_backbone(model: Backbone, r: int, alpha=LORA_ALPHA, dropout=LORA_DROPOUT,
                              attn_outproj: bool = ATTN_OUTPROJ_LORA):
    try: model_device = next(model.parameters()).device
    except StopIteration: model_device = torch.device("cpu")
    def _to_dev(m): m.to(model_device); return m
    model.proj = _to_dev(LoRAAdapter(model.proj, r, alpha, dropout))
    for layer in model.encoder.layers:
        layer.linear1 = _to_dev(LoRAAdapter(layer.linear1, r, alpha, dropout))
        layer.linear2 = _to_dev(LoRAAdapter(layer.linear2, r, alpha, dropout))
        if attn_outproj:
            layer.self_attn.out_proj = _to_dev(LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout))
    for p in model.head.parameters(): p.requires_grad = False
    return model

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

class Affine1D(nn.Module):
    def __init__(self):
        super().__init__(); self.a = nn.Parameter(torch.tensor(1.0)); self.b = nn.Parameter(torch.tensor(0.0))
    def forward(self, x): return self.a * x + self.b

class HeteroScalar(nn.Module):
    def __init__(self, init_log_sigma: float = 0.0):
        super().__init__(); self.log_sigma = nn.Parameter(torch.tensor(float(init_log_sigma)))
    def forward(self, x):
        # returns log_sigma broadcastable to x
        return self.log_sigma.expand_as(x)

class EMA:
    def __init__(self, named_params: Iterable[Tuple[str, torch.nn.Parameter]], decay: float = 0.995):
        self.decay = float(decay); self.shadow = {}
        for n, p in named_params:
            if p.requires_grad and p.data.dtype.is_floating_point:
                self.shadow[n] = p.data.detach().clone()
        self._backup = None
    def update(self, named_params: Iterable[Tuple[str, torch.nn.Parameter]]):
        for n, p in named_params:
            if n not in self.shadow or (self.shadow[n].shape != p.data.shape):
                # 初始化或形状变化时自愈
                self.shadow[n] = p.data.detach().clone()
            else:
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

@torch.no_grad()
def evaluate_dn(model_day, model_night, calib_day, calib_night, dl, device, ema_obj: 'EMA' = None):
    if ema_obj is not None: ema_obj.apply(model_day); ema_obj.apply(model_night)
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    for batch in dl:
        X = batch["X"].to(device)
        y = batch.get("y_mm", batch.get("y")).cpu().numpy()
        pred_d = calib_day(model_day(X)).detach().cpu().numpy()
        pred_n = calib_night(model_night(X)).detach().cpu().numpy()
        xm = batch["X"][:, -1, :].cpu().numpy()
        hours = np.arctan2(xm[:,20], xm[:,21]); hours = np.where(hours < 0, hours + 2*np.pi, hours)/(2*np.pi)*24.0
        night_mask = ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).astype(np.float32)
        pred = pred_d * (1.0 - night_mask) + pred_n * night_mask
        ys.append(y); ps.append(pred)
        last_meal.append(xm[:,18]); last_bolus.append(xm[:,19]); last_hsin.append(xm[:,20]); last_hcos.append(xm[:,21])
    y = np.concatenate(ys, 0); p = np.concatenate(ps, 0)
    if CLIP_PRED is not None: p = np.clip(p, CLIP_PRED[0], CLIP_PRED[1])
    meal = np.concatenate(last_meal, 0); bolus = np.concatenate(last_bolus, 0)
    hsin = np.concatenate(last_hsin, 0); hcos = np.concatenate(last_hcos, 0)
    if ema_obj is not None: ema_obj.restore(model_day); ema_obj.restore(model_night)
    m = metrics_by_slices(y, p, meal, bolus, hsin, hcos)
    return m, y, p, meal, bolus, atan2_to_hour(hsin, hcos)

def _safe_val(x, default): return x if (x is not None and np.isfinite(x)) else default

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

def composite_val_score_weighted(m: Dict[str, Dict[str, float]], pb_weight: float = 0.30) -> float:
    """D：根据 post_bolus 事件量动态调整验证目标权重。overall 权重随之补偿。"""
    ov = m["overall"]["MAE"]
    pb = _safe_val(m.get("post_bolus", {}).get("MAE", ov), ov)
    nt = _safe_val(m.get("night", {}).get("MAE", ov), ov)
    pbw = float(pb_weight); ovw = 1.0 - (pbw + float(VAL_NIGHT_WEIGHT))
    mae_mix = ovw*ov + pbw*pb + float(VAL_NIGHT_WEIGHT)*nt
    # 引入 RMSE（overall）与 R2 权重并做归一化，统一验证目标
    rm = _safe_val(m.get("overall", {}).get("RMSE", ov), ov)
    wr = max(0.0, float(VAL_RMSE_WEIGHT))
    r2 = _safe_val(m.get("overall", {}).get("R2", float("nan")), float("nan"))
    wr2 = max(0.0, float(VAL_R2_WEIGHT))
    if wr == 0.0 and wr2 == 0.0:
        return mae_mix
    # R2 越低惩罚越大（1 - R2），缺失则忽略
    r2_pen = 0.0
    if np.isfinite(r2):
        r2_pen = max(0.0, 1.0 - float(r2))
    denom = 1.0 + wr + (wr2 if np.isfinite(r2) else 0.0)
    return (mae_mix + wr * rm + (wr2 * r2_pen if np.isfinite(r2) else 0.0)) / denom

def cosine_anneal(start, end, t, T):
    if T <= 1: return end
    return end + 0.5*(start-end)*(1 + math.cos(math.pi * min(t,T)/T))

# =============== 训练（单配置） ===============
class Wrapped(nn.Module):
    def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
    def forward(self, x): return self.c(self.m(x))

def train_patient_with_cfg(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                           Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                           pid: str, device: torch.device,
                           lora_rank: int, epochs: int, patience: int,
                           lr: float, slice_focus: bool, screen_mode: bool=False,
                           attn_outproj: bool = ATTN_OUTPROJ_LORA,
                           ema_decay: float = EMA_DECAY_DEFAULT,
                           wd_lora: float = WD_LORA_DEFAULT,
                           force_disable_meal_diff: bool = False,
                           return_score_traj: bool = False,
                           meal_diff_min_events: int = MEAL_DIFF_MIN_EVENTS,
                           meal_diff_lambda_base: float = MEAL_DIFF_LAMBDA_BASE,
                           pb_weight_override: float | None = None):

    # 统计：验证集餐后/胰岛素事件量（用于门控与 D-权重）
    val_meal_events  = int((Xva[:, -1, 18] > MEAL_TH).sum())
    val_bolus_events = int((Xva[:, -1, 19] > BOLUS_TH).sum())
    pb_weight = 0.20 if (pb_weight_override is None and val_bolus_events < 200) else (pb_weight_override or 0.30)

    mu = float(np.mean(ytr_mm)); sigma = float(np.std(ytr_mm)); sigma = 1.0 if sigma <= 1e-6 else sigma
    ytr_std = (ytr_mm - mu) / sigma

    dl_tr = DataLoader(NPZWindowDataset(Xtr, y_std=ytr_std, y_mm=ytr_mm), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, y_mm=yva_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, y_mm=yte_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 门控 meal_diff（长尾禁用；非长尾分段已在 dynamic_rank_training 决定传入）
    eff_meal_lambda = 0.0 if force_disable_meal_diff else (meal_diff_lambda_base if val_meal_events >= meal_diff_min_events else 0.0)
    if eff_meal_lambda == 0.0:
        print(f"[gate] {pid}: val post_meal events={val_meal_events} < {meal_diff_min_events} or forced off; disable meal_diff.")

    # 构建/载权
    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"], num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank, attn_outproj=attn_outproj)
    # Stage-B: optional init from cluster-level LoRA (state dict with lora_* keys)
    init_path = os.environ.get("STAGEB_INIT_CLUSTER_LORA")
    if init_path and os.path.exists(init_path) and int(lora_rank) > 0:
        try:
            init_sd = torch.load(init_path, map_location="cpu")
            msd = model.state_dict()
            adapted = 0; skipped = 0; exact = 0
            for k, v in init_sd.items():
                if not ("lora_A" in k or "lora_B" in k):
                    continue
                if k not in msd:
                    continue
                tgt = msd[k]
                if v.shape == tgt.shape:
                    msd[k] = v
                    exact += 1
                    continue
                # shape-adapt ranks if only rank dimension differs
                # A: (r_parent, in) -> (r_child, in); B: (out, r_parent) -> (out, r_child)
                try:
                    if SVD_INIT:
                        # SVD projection on effective delta = B@A to target rank
                        base_name = k.split('.lora_')[0]
                        A_key = base_name + '.lora_A.weight'
                        B_key = base_name + '.lora_B.weight'
                        if (A_key in init_sd) and (B_key in init_sd) and (A_key in msd) and (B_key in msd):
                            A_p = init_sd[A_key]; B_p = init_sd[B_key]
                            delta = B_p @ A_p  # [out,in]
                            # target shapes
                            A_t = msd[A_key]; B_t = msd[B_key]
                            r_child = A_t.shape[0]
                            # SVD
                            try:
                                U, S, Vh = torch.linalg.svd(delta, full_matrices=False)
                            except Exception:
                                U, S, Vh = torch.svd(delta)
                            r_use = min(r_child, S.shape[0])
                            Sr = torch.sqrt(S[:r_use])
                            Ar = (torch.diag(Sr) @ Vh[:r_use, :])  # [r_use, in]
                            Br = (U[:, :r_use] @ torch.diag(Sr))   # [out, r_use]
                            # place into target with zero-pad if needed
                            newA = torch.zeros_like(A_t); newB = torch.zeros_like(B_t)
                            newA[:r_use, :] = Ar; newB[:, :r_use] = Br
                            msd[A_key] = newA; msd[B_key] = newB
                            adapted += 1
                            continue
                    if "lora_A" in k and v.shape[1] == tgt.shape[1]:
                        r_parent, in_dim = v.shape
                        r_child, in_tgt  = tgt.shape
                        if in_dim == in_tgt:
                            if r_parent >= r_child:
                                msd[k] = v[:r_child, :]
                            else:
                                new = torch.zeros_like(tgt)
                                new[:r_parent, :] = v
                                msd[k] = new
                            adapted += 1
                            continue
                    if "lora_B" in k and v.shape[0] == tgt.shape[0]:
                        out_dim, r_parent = v.shape
                        out_tgt, r_child  = tgt.shape
                        if out_dim == out_tgt:
                            if r_parent >= r_child:
                                msd[k] = v[:, :r_child]
                            else:
                                new = torch.zeros_like(tgt)
                                new[:, :r_parent] = v
                                msd[k] = new
                            adapted += 1
                            continue
                    # fallback
                    skipped += 1
                except Exception:
                    skipped += 1
            model.load_state_dict(msd, strict=False)
            print(f"[StageB] Loaded cluster init LoRA from {init_path} (exact={exact}, adapted={adapted}, skipped={skipped})")
        except Exception as e:
            print(f"[StageB] Warn: failed to load cluster init LoRA: {e}")
    model.to(device)

    if DN_LORA:
        # day-night two LoRA branches
        model_day = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"], num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
        model_day.load_state_dict(model_base_sd, strict=True)
        # 允许 day/night 使用不同 rank
        r_day = int(os.environ.get("STAGEB_RANKS_DAY", str(lora_rank)))
        inject_lora_into_backbone(model_day, r=r_day, attn_outproj=attn_outproj)
        model_day.to(device)
        model_night = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"], num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
        model_night.load_state_dict(model_base_sd, strict=True)
        r_ngt = int(os.environ.get("STAGEB_RANKS_NIGHT", str(lora_rank)))
        inject_lora_into_backbone(model_night, r=r_ngt, attn_outproj=attn_outproj)
        model_night.to(device)
        for p in model_day.parameters(): p.requires_grad = False
        for p in model_night.parameters(): p.requires_grad = False
        lora_named_day = [(f"day::{n}", p) for n,p in model_day.named_parameters() if ("lora_A" in n or "lora_B" in n)]
        lora_named_night = [(f"night::{n}", p) for n,p in model_night.named_parameters() if ("lora_A" in n or "lora_B" in n)]
        for _, p in lora_named_day + lora_named_night: p.requires_grad = True
        bias_named_day = [(f"day::{n}", p) for n,p in enable_bitfit_biases(model_day, last_k=2)]
        bias_named_night = [(f"night::{n}", p) for n,p in enable_bitfit_biases(model_night, last_k=2)]
        calib_day = Affine1D().to(device)
        calib_night = Affine1D().to(device)
    else:
        # 只训 LoRA + BitFit + 仿射
        for p in model.parameters(): p.requires_grad = False
        lora_named = [(n,p) for n,p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)]
        for _, p in lora_named: p.requires_grad = True
        bias_named = enable_bitfit_biases(model, last_k=2)
        calib = Affine1D().to(device)

    if DN_LORA:
        param_groups = [
            {"params": [p for _,p in lora_named_day],   "lr": lr,         "weight_decay": wd_lora},
            {"params": [p for _,p in bias_named_day],   "lr": lr * 0.1,   "weight_decay": 0.0},
            {"params": [p for _,p in lora_named_night], "lr": lr,         "weight_decay": wd_lora},
            {"params": [p for _,p in bias_named_night], "lr": lr * 0.1,   "weight_decay": 0.0},
            {"params": [calib_day.a],                   "lr": lr * 0.5,   "weight_decay": 0.0},
            {"params": [calib_day.b],                   "lr": lr * CALIB_B_LR_MULT, "weight_decay": CALIB_B_WD},
            {"params": [calib_night.a],                 "lr": lr * 0.5,   "weight_decay": 0.0},
            {"params": [calib_night.b],                 "lr": lr * CALIB_B_LR_MULT, "weight_decay": CALIB_B_WD},
        ]
    else:
        param_groups = [
            {"params": [p for _,p in lora_named], "lr": lr,         "weight_decay": wd_lora},
            {"params": [p for _,p in bias_named], "lr": lr * 0.1,   "weight_decay": 0.0},
            {"params": [calib.a],                "lr": lr * 0.5,   "weight_decay": 0.0},
            {"params": [calib.b],                "lr": lr * CALIB_B_LR_MULT, "weight_decay": CALIB_B_WD}
        ]
    hetero = None
    if HETERO_NLL:
        hetero = HeteroScalar(init_log_sigma=0.0).to(device)
        param_groups.append({"params": hetero.parameters(), "lr": lr * 0.1, "weight_decay": 0.0})

    opt = torch.optim.AdamW(param_groups, weight_decay=0.0)

    crit = nn.SmoothL1Loss(beta=1.0, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=1/3, patience=2, min_lr=1e-5)

    if DN_LORA:
        ema = EMA(lora_named_day + bias_named_day + lora_named_night + bias_named_night +
                  [(f"day::calib.{n}", p) for n,p in calib_day.named_parameters()] +
                  [(f"night::calib.{n}", p) for n,p in calib_night.named_parameters()], decay=float(ema_decay))
    else:
        ema = EMA(lora_named + bias_named + [(f"calib.{n}", p) for n,p in calib.named_parameters()], decay=float(ema_decay))

    best_score = float("inf"); best_lora_sd = None; best_calib_sd = None
    best_epoch = -1; no_improve = 0
    val_score_traj: List[float] = []

    # warm-start calib
    @torch.no_grad()
    def warm_start():
        idx = np.arange(len(Xtr))
        if len(idx) > 6000: np.random.shuffle(idx); idx = idx[:6000]
        xs = torch.from_numpy(Xtr[idx]).to(device)
        y = ytr_mm[idx].astype(np.float64)
        if DN_LORA:
            # compute hours and masks
            xm = torch.from_numpy(Xtr[idx])[:, -1, :]
            hours = torch.atan2(xm[:,20], xm[:,21])
            hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
            night_mask = (hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])
            # day branch
            model_day.eval(); model_night.eval()
            base_d_list, base_n_list = [], []
            for i in range(0, xs.size(0), 2048):
                base_d_list.append(model_day(xs[i:i+2048]).detach().cpu().numpy())
                base_n_list.append(model_night(xs[i:i+2048]).detach().cpu().numpy())
            base_d = np.concatenate(base_d_list, 0).astype(np.float64)
            base_n = np.concatenate(base_n_list, 0).astype(np.float64)
            # fit separate a,b
            def fit_ab(base, mask):
                if mask.sum().item() < 20:
                    return 1.0, 0.0
                base_m = base[mask.cpu().numpy()]
                y_m = y[mask.cpu().numpy()]
                mx, my = base_m.mean(), y_m.mean()
                varx = np.var(base_m) + 1e-6
                a = float(np.mean((base_m-mx)*(y_m-my)) / varx)
                b = float(my - a*mx)
                a = float(np.clip(a, 0.5, 1.5)); b = float(np.clip(b, -3.0, 3.0))
                return a, b
            a_d, b_d = fit_ab(base_d, ~night_mask)
            a_n, b_n = fit_ab(base_n, night_mask)
            calib_day.a.data.fill_(a_d); calib_day.b.data.fill_(b_d)
            calib_night.a.data.fill_(a_n); calib_night.b.data.fill_(b_n)
            print(f"[warm-start] {pid} r={lora_rank} (day): a={a_d:.3f}, b={b_d:.3f}; (night): a={a_n:.3f}, b={b_n:.3f}")
        else:
            model.eval()
            base_list = []
            for i in range(0, xs.size(0), 2048):
                base_list.append(model(xs[i:i+2048]).detach().cpu().numpy())
            base = np.concatenate(base_list, 0).astype(np.float64)
            mx, my = base.mean(), y.mean()
            varx = np.var(base) + 1e-6
            a = float(np.mean((base-mx)*(y-my)) / varx)
            b = float(my - a*mx)
            a = float(np.clip(a, 0.5, 1.5)); b = float(np.clip(b, -3.0, 3.0))
            calib.a.data.fill_(a); calib.b.data.fill_(b)
            print(f"[warm-start] {pid} r={lora_rank}: a={a:.3f}, b={b:.3f}")
    warm_start()

    if DN_LORA:
        b_day = 0.0 if 'calib_day' not in locals() else float(calib_day.b.data.item())
        b_ngt = 0.0 if 'calib_night' not in locals() else float(calib_night.b.data.item())
        freeze_calib = (abs(b_day) > 2.5 or abs(b_ngt) > 2.5) or (len(Xtr) < 4000)
        if freeze_calib:
            calib_day.a.requires_grad = True;  calib_day.b.requires_grad = True
            calib_night.a.requires_grad = True; calib_night.b.requires_grad = True
            calib_day.b.data.clamp_(-1.5, 1.5); calib_night.b.data.clamp_(-1.5, 1.5)
            print(f"[calib] {pid}: micro-learn calib b (day/night) (lr_mult={CALIB_B_LR_MULT}, wd={CALIB_B_WD}); b_day={b_day:.3f}, b_night={b_ngt:.3f}")
    else:
        freeze_calib = (abs(float(calib.b.data.item())) > 2.5) or (len(Xtr) < 4000)
        if freeze_calib:
            # 轻解冻升级版：b 允许微学习（极小lr+强WD）并限幅，a 正常学习
            calib.a.requires_grad = True
            calib.b.requires_grad = True
            calib.b.data.clamp_(-1.5, 1.5)
            print(f"[calib] {pid}: micro-learn calib b (lr_mult={CALIB_B_LR_MULT}, wd={CALIB_B_WD}), a trainable; b={float(calib.b.data.item()):.3f}")

    for epoch in range(1, epochs+1):
        if DN_LORA:
            model_day.train(); model_night.train(); calib_day.train(); calib_night.train()
        else:
            model.train(); calib.train()
        # 权重退火
        if WEIGHT_ANNEAL and not screen_mode:
            w_meal  = cosine_anneal(W_MEAL_MAX,  W_MEAL_MIN,  epoch-1, epochs)
            w_bolus = cosine_anneal(W_BOLUS_MAX, W_BOLUS_MIN, epoch-1, epochs)
        else:
            w_meal, w_bolus = W_MEAL_MIN, W_BOLUS_MIN

        for _batch_idx, batch in enumerate(dl_tr):
            X = batch["X"].to(device)
            y_std = batch["y_std"].to(device)
            y_mm  = batch["y_mm"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                if DN_LORA:
                    base_d = model_day(X); base_n = model_night(X)
                    pred_d = calib_day(base_d); pred_n = calib_night(base_n)
                    xm = X[:, -1, :]
                    hours_t = torch.atan2(xm[:,20], xm[:,21])
                    hours_t = torch.where(hours_t < 0, hours_t + 2*math.pi, hours_t) / (2*math.pi) * 24.0
                    night_mask = ((hours_t >= NIGHT_HOURS[0]) & (hours_t < NIGHT_HOURS[1])).float().unsqueeze(-1)
                    pred = pred_d*(1.0-night_mask.squeeze(-1)) + pred_n*night_mask.squeeze(-1)
                else:
                    base = model(X)
                    pred = calib(base)
                pred_std = (pred - mu) / float(sigma)
                loss_per = crit(pred_std, y_std)

                # 样本加权
                xm = X[:, -1, :]
                w = torch.ones_like(y_std)
                w = w + w_meal  * (xm[:, 18] > MEAL_TH).float()
                w = w + w_bolus * (xm[:, 19] > BOLUS_TH).float()
                hours = torch.atan2(xm[:,20], xm[:,21])
                hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
                w = w + W_NIGHT * ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()
                w = w + W_LOW   * (y_mm < LOW_THR).float()
                w = w + W_HIGH  * (y_mm >= HIGH_THR).float()

                data_loss = (loss_per * (float(sigma) * w)).mean()
                if DN_LORA:
                    reg_loss  = LAMBDA_A * ((calib_day.a - 1.0)**2 + (calib_night.a - 1.0)**2) + LAMBDA_B * (calib_day.b**2 + calib_night.b**2)
                    if LAMBDA_COUPLE > 0.0:
                        reg_loss = reg_loss + LAMBDA_COUPLE * ((calib_day.a - calib_night.a)**2 + (calib_day.b - calib_night.b)**2)
                else:
                    reg_loss  = LAMBDA_A * (calib.a - 1.0)**2 + LAMBDA_B * (calib.b**2)

                # 事件差分（bolus + meal[门控]）
                err_mm = torch.abs(pred - y_mm)
                # 统一MSE尺度：用标准化残差计算，再按 sigma 缩放以与MAE一致
                sq_err_std = (pred_std - y_std) ** 2

                # bolus 差分
                m_b  = (xm[:, 19] > BOLUS_TH); m_nb = ~m_b
                if m_b.any() and m_nb.any():
                    mae_b  = err_mm[m_b].mean(); mae_nb = err_mm[m_nb].mean()
                    diff_b = torch.relu((mae_b - mae_nb) - BOLUS_DIFF_MARGIN)
                    diff_loss_bolus = BOLUS_DIFF_LAMBDA * diff_b
                else:
                    diff_loss_bolus = 0.0

                # meal 差分
                m_m  = (xm[:, 18] > MEAL_TH); m_nm = ~m_m
                if (eff_meal_lambda > 0.0) and m_m.any() and m_nm.any():
                    mae_m  = err_mm[m_m].mean(); mae_nm = err_mm[m_nm].mean()
                    diff_m = torch.relu((mae_m - mae_nm) - MEAL_DIFF_MARGIN)
                    diff_loss_meal = eff_meal_lambda * diff_m
                else:
                    diff_loss_meal = 0.0

                # MSE 混合（整体 + 夜间专属）
                mse_loss = 0.0
                if LAMBDA_MSE > 0.0:
                    mse_loss = LAMBDA_MSE * (sq_err_std * float(sigma) * w).mean()
                night_mse_loss = 0.0
                if LAMBDA_NIGHT_MSE > 0.0:
                    night_mask = (((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()).detach()
                    night_mse_loss = LAMBDA_NIGHT_MSE * (sq_err_std * float(sigma) * night_mask).mean()

                # 夜间均值偏置惩罚：压系统性夜间偏置
                night_bias_loss = 0.0
                if LAMBDA_NIGHT_BIAS > 0.0:
                    if 'night_mask' not in locals():
                        night_mask = (((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()).detach()
                    if torch.any(night_mask > 0):
                        night_mean_err = (pred - y_mm)[night_mask.bool()].mean()
                        night_bias_loss = LAMBDA_NIGHT_BIAS * (night_mean_err ** 2)

                # Hetero-NLL 项（显式建模噪声，夜间加权）
                nll_loss = 0.0
                if HETERO_NLL and hetero is not None and (NLL_W > 0.0 or NIGHT_NLL_W > 0.0):
                    log_sigma = hetero(pred).clamp(-4.0, 3.0)
                    nll = 0.5 * torch.exp(-2.0*log_sigma) * ((pred - y_mm)**2) + log_sigma
                    nll_loss = NLL_W * nll.mean()
                    night_mask = (((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()).detach()
                    if torch.any(night_mask > 0):
                        nll_night = (nll * night_mask).sum() / (night_mask.sum() + 1e-6)
                        nll_loss = nll_loss + NIGHT_NLL_W * nll_night

                loss = data_loss + reg_loss + diff_loss_bolus + diff_loss_meal + \
                       mse_loss + night_mse_loss + night_bias_loss + nll_loss

            scaler.scale(loss).backward()
            if DN_LORA:
                torch.nn.utils.clip_grad_norm_([p for _,p in lora_named_day] + [p for _,p in bias_named_day] + 
                                               [p for _,p in lora_named_night] + [p for _,p in bias_named_night] + 
                                               list(calib_day.parameters()) + list(calib_night.parameters()), CLIP_NORM)
            else:
                torch.nn.utils.clip_grad_norm_([p for _,p in lora_named] + [p for _,p in bias_named] + list(calib.parameters()), CLIP_NORM)
            scaler.step(opt); scaler.update()
            if DN_LORA:
                ema.update(lora_named_day + bias_named_day + lora_named_night + bias_named_night +
                           [(f"day::calib.{n}", p) for n,p in calib_day.named_parameters() if p.requires_grad] +
                           [(f"night::calib.{n}", p) for n,p in calib_night.named_parameters() if p.requires_grad])
            else:
                ema.update(lora_named + bias_named + [(f"calib.{n}", p) for n,p in calib.named_parameters() if p.requires_grad])

        # 验证（EMA）
        if DN_LORA:
            model_day.eval(); model_night.eval(); calib_day.eval(); calib_night.eval()
            m_val, *_ = evaluate_dn(model_day, model_night, calib_day, calib_night, dl_va, device, ema_obj=ema)
        else:
            model.eval(); calib.eval()
            wrapped = Wrapped(model, calib).to(device)
            m_val, *_ = evaluate(wrapped, dl_va, device, ema_obj=ema)
        score = composite_val_score_weighted(m_val, pb_weight) if slice_focus else m_val["overall"]["MAE"]
        scheduler.step(score)

        # 早停
        val_score_traj.append(float(score))
        if score < best_score - EARLYSTOP_MIN_DELTA:
            best_score = score; best_epoch = epoch; no_improve = 0
            if DN_LORA:
                best_day_lora_sd  = {k: v.detach().cpu() for k, v in model_day.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
                best_night_lora_sd= {k: v.detach().cpu() for k, v in model_night.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
                best_day_calib_sd = {k: v.detach().cpu() for k, v in calib_day.state_dict().items()}
                best_night_calib_sd= {k: v.detach().cpu() for k, v in calib_night.state_dict().items()}
            else:
                best_lora_sd  = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
                best_calib_sd = {k: v.detach().cpu() for k, v in calib.state_dict().items()}
        else:
            no_improve += 1
            if (epoch >= MIN_EPOCHS) and (no_improve >= patience):
                break

    # 恢复最佳并评估
    if DN_LORA:
        # save and eval dn
        # save
        if SAVE_LORA_WEIGHTS and best_day_lora_sd is not None:
            # Use best weights for DN path
            msd_day = model_day.state_dict(); msd_day.update(best_day_lora_sd); model_day.load_state_dict(msd_day, strict=False)
            msd_night = model_night.state_dict(); msd_night.update(best_night_lora_sd); model_night.load_state_dict(msd_night, strict=False)
            calib_day.load_state_dict(best_day_calib_sd, strict=True)
            calib_night.load_state_dict(best_night_calib_sd, strict=True)
            torch.save({k: v.detach().cpu() for k,v in model_day.state_dict().items() if ("lora_A" in k or "lora_B" in k)},
                       os.path.join(OUT_DIR, f"lora_{pid}_day_r{lora_rank}.pt"))
            torch.save({k: v.detach().cpu() for k,v in model_night.state_dict().items() if ("lora_A" in k or "lora_B" in k)},
                       os.path.join(OUT_DIR, f"lora_{pid}_night_r{lora_rank}.pt"))
            torch.save({k: v.detach().cpu() for k,v in calib_day.state_dict().items()}, os.path.join(OUT_DIR, f"affine_{pid}_day.pt"))
            torch.save({k: v.detach().cpu() for k,v in calib_night.state_dict().items()}, os.path.join(OUT_DIR, f"affine_{pid}_night.pt"))
        m_val, yv, pv, me_v, bo_v, hr_v = evaluate_dn(model_day, model_night, calib_day, calib_night, dl_va, device, ema_obj=ema)
        m_tst, yt, pt, me_t, bo_t, hr_t = evaluate_dn(model_day, model_night, calib_day, calib_night, dl_te, device, ema_obj=ema)
    else:
        if best_lora_sd is not None:
            msd = model.state_dict(); msd.update(best_lora_sd); model.load_state_dict(msd, strict=False)
        if best_calib_sd is not None:
            calib.load_state_dict(best_calib_sd, strict=True)
        wrapped = Wrapped(model, calib).to(device)
        m_val, yv, pv, me_v, bo_v, hr_v = evaluate(wrapped, dl_va, device, ema_obj=ema)
        m_tst, yt, pt, me_t, bo_t, hr_t = evaluate(wrapped, dl_te, device, ema_obj=ema)

    hp = {"rank": lora_rank, "epochs": best_epoch if best_epoch>0 else epochs,
          "patience": patience, "mu": mu, "sigma": sigma, "lr": lr,
          "best_score": best_score, "anneal": WEIGHT_ANNEAL,
          "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                       "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT},
          "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
          "ema": float(ema_decay),
          "loss": {"bolus_diff_lambda": BOLUS_DIFF_LAMBDA, "bolus_diff_margin": BOLUS_DIFF_MARGIN,
                   "meal_diff_lambda": eff_meal_lambda, "meal_diff_margin": MEAL_DIFF_MARGIN,
                   "lambda_mse": float(LAMBDA_MSE), "lambda_night_mse": float(LAMBDA_NIGHT_MSE),
                   "lambda_night_bias": float(LAMBDA_NIGHT_BIAS),
                   "val_rmse_weight": float(VAL_RMSE_WEIGHT)},
          "gates": {"val_meal_events": val_meal_events, "meal_diff_min_events": meal_diff_min_events,
                    "force_disable_meal_diff": bool(force_disable_meal_diff),
                    "val_bolus_events": val_bolus_events, "pb_weight": pb_weight},
          "attn_outproj": bool(attn_outproj),
          "dn_lora": bool(DN_LORA), "svd_init": bool(SVD_INIT), "hetero_nll": bool(HETERO_NLL),
          "earlystop": {"min_epochs": MIN_EPOCHS, "min_delta": EARLYSTOP_MIN_DELTA}}
    preds_val = (yv, pv, me_v, bo_v, hr_v)
    preds_tst = (yt, pt, me_t, bo_t, hr_t)
    if return_score_traj:
        hp["val_score_traj"] = [float(x) for x in val_score_traj[-(5*4):]]
    return m_val, m_tst, preds_val, preds_tst, hp

# =============== 动态 rank 选择（四条补丁主要在此） ===============
def dynamic_rank_training(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                          Xtr, ytr, Xva, yva, Xte, yte,
                          pid: str, device: torch.device):
    n_train = int(len(Xtr)); val_N = int(len(Xva))
    val_meal_events  = int((Xva[:, -1, 18] > MEAL_TH).sum())
    val_bolus_events = int((Xva[:, -1, 19] > BOLUS_TH).sum())

    # 1) r=0 对照（短训）
    mv_r0, mt_r0, *_ = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr, Xva, yva, Xte, yte,
        pid, device, lora_rank=0, epochs=R0_EPOCHS, patience=R0_PATIENCE, lr=R0_LR,
        slice_focus=True, screen_mode=True, attn_outproj=False,
        return_score_traj=False
    )
    r0_mae = mv_r0["overall"]["MAE"]

    # 2) 预筛多 rank（短训，稳健评分 + D 权重）
    mae_by_rank: Dict[int, float] = {}; screen_records = []
    # 预判长尾（确定筛选时长/窗口）
    prelim_is_long_tail = (n_train < LONGTAIL_N_TRAIN_THR) or (r0_mae > R0_MAE_LONGTAIL)
    scr_epochs, scr_pat = SCREEN_EPOCHS, SCREEN_PATIENCE
    if val_N < SMALL_VAL_N: scr_epochs, scr_pat = SMALL_VAL_SCREEN_EPOCHS, SMALL_VAL_SCREEN_PATIENCE
    if prelim_is_long_tail and (val_N < TINY_VAL_N): scr_epochs, scr_pat = TINY_VAL_EPOCHS, TINY_VAL_PATIENCE
    stable_k = STABLE_K_LARGE if (val_N >= 1000) else STABLE_K_SMALL
    if prelim_is_long_tail and (val_N < TINY_VAL_N): stable_k = STABLE_K_LARGE
    pb_weight = 0.20 if val_bolus_events < 200 else 0.30  # D：切片样本少则下调权重

    for r in RANK_SCREEN:
        mv, *_ , hp = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr, Xva, yva, Xte, yte,
            pid, device, lora_rank=r, epochs=scr_epochs, patience=scr_pat, lr=LR,
            slice_focus=True, screen_mode=True, attn_outproj=False,
            return_score_traj=True, pb_weight_override=pb_weight
        )
        traj = hp.get("val_score_traj", [])
        stable = stable_score_from_traj(traj, k=stable_k)
        mae_by_rank[r] = float(stable)
        screen_records.append({"rank": r, "val_mae_stable": float(stable), "traj_tail": traj, "stable_k": stable_k, "pb_weight": pb_weight})

    # 真正长尾判定（含 imp32 线索）
    imp8  = r0_mae - mae_by_rank.get(8,  1e9)
    imp16 = r0_mae - mae_by_rank.get(16, 1e9)
    imp32 = r0_mae - mae_by_rank.get(32, 1e9)
    is_long_tail = (n_train < LONGTAIL_N_TRAIN_THR) \
        or (r0_mae > R0_MAE_LONGTAIL) \
        or ((imp32 - max(imp8, imp16)) > LONGTAIL_IMPROVE_GAP_THR)

    # 先选稳健分最小者
    chosen_rank = min(mae_by_rank, key=lambda r: mae_by_rank[r])

    # ——B：止损（先做一次全局止损，避免无增益 LoRA）——
    best_rank = chosen_rank; best_stable = mae_by_rank[best_rank]
    best_imp = r0_mae - best_stable
    if (best_imp < STOPLOSS_IMP_MIN) or (best_stable > (r0_mae - STOPLOSS_VAL_BUFFER)):
        chosen_rank = 0  # 跳过 LoRA

    # 长尾 + 小验证回退（保留）
    if (chosen_rank != 0) and is_long_tail and (val_N < SMALL_VAL_N):
        if chosen_rank == 8:
            if (mae_by_rank.get(16, 1e9) - mae_by_rank[8]) <= 0.02:
                chosen_rank = 16
        elif chosen_rank == 16:
            if (mae_by_rank.get(32, 1e9) - mae_by_rank[16]) <= 0.02:
                chosen_rank = 32

    # ——A：长尾·小验证不过度保守——允许 r=8
    if is_long_tail and (val_N >= ALLOW_R8_MIN_VALN) and (val_N < TINY_VAL_N) and (imp8 >= ALLOW_R8_MIN_IMP8):
        chosen_rank = 8

    # 非长尾"胜者晋级"：r16 对 r8 稳定优势足够大则强制 16（并且优先级高于非长尾达标）
    winner_forced = False
    if (chosen_rank != 0) and (not is_long_tail):
        s8  = mae_by_rank.get(8,  1e9)
        s16 = mae_by_rank.get(16, 1e9)
        if s16 <= (s8 - ABS_WIN_MARGIN_16_OVER_8):
            chosen_rank = 16; winner_forced = True

    # 历史 rank 黏着（仅非长尾；若已胜者晋级，则不覆盖）
    prev_rank = find_prev_rank(str(pid))
    if (chosen_rank != 0) and (prev_rank in mae_by_rank) and (not is_long_tail) and (not winner_forced):
        if (mae_by_rank[chosen_rank] + STICKINESS_EPS) >= mae_by_rank[prev_rank]:
            chosen_rank = int(prev_rank)

    # 非长尾目标阈值（若未胜者晋级）
    if (chosen_rank != 0) and (not is_long_tail) and (not winner_forced):
        if imp8 >= NONLONG_DELTA_TARGET: chosen_rank = 8
        elif imp16 >= NONLONG_DELTA_TARGET: chosen_rank = 16
        elif imp32 >= NONLONG_DELTA_TARGET: chosen_rank = min(16, RANK_CAP_NON_LONGTAIL)
        else: chosen_rank = min(chosen_rank, 16)

    # out_proj 开关（保持）
    OUTPROJ_GAIN_THR = 0.010
    sorted_imps = sorted([imp8, imp16, imp32])
    enable_outproj = (n_train >= 8000) and ((sorted_imps[-1] - sorted_imps[-2]) > OUTPROJ_GAIN_THR) and (chosen_rank == 32)

    # 长尾高秩稳态
    cond_longtail_high = is_long_tail and (chosen_rank >= 16)
    ema_decay = EMA_DECAY_LONGTAIL_HIGH if cond_longtail_high else EMA_DECAY_DEFAULT
    wd_lora  = WD_LORA_LONGTAIL_HIGH if cond_longtail_high else WD_LORA_DEFAULT

    # 损失开关：长尾禁用 meal_diff；非长尾分段（C）
    force_disable_meal_diff = bool(DISABLE_MEAL_DIFF_FOR_LONGTAIL and is_long_tail)
    md_min_events = MEAL_DIFF_MIN_EVENTS_LONGTAIL if is_long_tail else MEAL_DIFF_MIN_EVENTS
    eff_meal_lambda_base = MEAL_DIFF_LAMBDA_BASE
    if not is_long_tail:
        eff_meal_lambda_base = 0.06 if val_meal_events >= 200 else 0.05

    # 3) 最终长训
    mv, mt, preds_val, preds_tst, hp = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr, Xva, yva, Xte, yte,
        pid, device, lora_rank=chosen_rank, epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE, lr=LR,
        slice_focus=True, screen_mode=False, attn_outproj=enable_outproj,
        ema_decay=ema_decay, wd_lora=wd_lora,
        force_disable_meal_diff=force_disable_meal_diff,
        meal_diff_min_events=md_min_events, meal_diff_lambda_base=eff_meal_lambda_base,
        pb_weight_override=(0.20 if val_bolus_events < 200 else 0.30)  # D
    )

    # 安全阀：夜间/R2 回退则回退到 r=0 结果
    try:
        night_mae_delta = float(mv.get("night", {}).get("MAE", 1e9)) - float(mv_r0.get("night", {}).get("MAE", 1e9))
        r2_delta = float(mv.get("overall", {}).get("R2", -1e9)) - float(mv_r0.get("overall", {}).get("R2", -1e9))
        if (night_mae_delta >= -1e-6) or (r2_delta <= -1e-3):
            hp["rank"] = 0
            mv, mt = mv_r0, mt_r0
    except Exception:
        pass

    info = {"rank": chosen_rank, "is_long_tail": bool(is_long_tail), "n_train": n_train, "val_N": val_N,
            "r0_mae": float(r0_mae),
            "screen": {"imp8": float(imp8), "imp16": float(imp16), "imp32": float(imp32)},
            "attn_outproj": bool(enable_outproj), "mae_by_rank": mae_by_rank,
            "prev_rank": prev_rank, "stable_k": stable_k,
            "meal_diff_lambda_base": eff_meal_lambda_base,
            "val_meal_events": val_meal_events, "val_bolus_events": val_bolus_events,
            "pb_weight": (0.20 if val_bolus_events < 200 else 0.30)}
    return (mv, mt, preds_val, preds_tst, info, mv_r0, mt_r0, screen_records)

# =============== 主流程（与 step5 相同） ===============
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

    # 患者列表（可选白名单）
    all_pids = sorted(set(pid_tr.tolist()) | set(pid_va.tolist()) | set(pid_te.tolist()), key=lambda x: norm_pid_to_int(x))
    pid_whitelist = os.environ.get("STAGEA_PID_WHITELIST")
    if pid_whitelist:
        keep = set(pid_whitelist.split(","))
        all_pids = [p for p in all_pids if str(p) in keep]

    metrics = {"cfg": {
                    "seed": SEED, "batch_size": BATCH_SIZE, "lr": LR, "wd": WEIGHT_DECAY,
                    "clip_norm": CLIP_NORM, "screen_epochs": SCREEN_EPOCHS, "final_epochs": FINAL_EPOCHS,
                    "patience": {"screen": SCREEN_PATIENCE, "final": FINAL_PATIENCE, "r0": R0_PATIENCE},
                    "backbone": backbone_cfg, "ranks": RANK_SCREEN,
                    "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                                 "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT, "anneal": WEIGHT_ANNEAL},
                    "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
                    "ema": {"default": EMA_DECAY_DEFAULT, "longtail_high": EMA_DECAY_LONGTAIL_HIGH},
                    "attn_outproj_lora_default": ATTN_OUTPROJ_LORA,
                    "longtail": {"rank_cap_non_longtail": RANK_CAP_NON_LONGTAIL,
                                 "longtail_n_train_thr": LONGTAIL_N_TRAIN_THR,
                                 "r0_mae_longtail": R0_MAE_LONGTAIL,
                                 "longtail_improve_gap_thr": LONGTAIL_IMPROVE_GAP_THR,
                                 "nonlong_delta_target": NONLONG_DELTA_TARGET,
                                 "longtail_delta_target": LONGTAIL_DELTA_TARGET},
                    "meal_diff": {"base": MEAL_DIFF_LAMBDA_BASE, "margin": MEAL_DIFF_MARGIN,
                                  "min_events": MEAL_DIFF_MIN_EVENTS,
                                  "min_events_longtail": MEAL_DIFF_MIN_EVENTS_LONGTAIL,
                                  "disable_for_longtail": DISABLE_MEAL_DIFF_FOR_LONGTAIL,
                                  "nonlong_event_split": 200,
                                  "nonlong_low_base": 0.05, "nonlong_high_base": 0.06},
                    "earlystop": {"min_epochs": MIN_EPOCHS, "min_delta": EARLYSTOP_MIN_DELTA},
                    "rank_screen": {"stable_k_small": STABLE_K_SMALL, "stable_k_large": STABLE_K_LARGE,
                                    "small_val_n": SMALL_VAL_N, "small_val_epochs": SMALL_VAL_SCREEN_EPOCHS,
                                    "small_val_patience": SMALL_VAL_SCREEN_PATIENCE,
                                    "tiny_val_n": TINY_VAL_N, "tiny_val_epochs": TINY_VAL_EPOCHS,
                                    "tiny_val_patience": TINY_VAL_PATIENCE,
                                    "stickiness_eps": STICKINESS_EPS,
                                    "abs_win_margin_16_over_8": ABS_WIN_MARGIN_16_OVER_8,
                                    "stoploss_imp_min": STOPLOSS_IMP_MIN,
                                    "stoploss_val_buffer": STOPLOSS_VAL_BUFFER,
                                    "allow_r8_min_valn": ALLOW_R8_MIN_VALN,
                                    "allow_r8_min_imp8": ALLOW_R8_MIN_IMP8},
                    "run_id": RUN_ID
                },
               "per_patient": {}, "aggregate": {}}

    rows_csv: List[dict] = []
    results_rank = {}

    # 可选：小范围 sanity check
    # target = {'P22','P23','P07'}

    for pid in all_pids:
        # if str(pid) not in target: continue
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
        results_rank[str(pid)] = {"screen": screen_records,
                                  "chosen_rank": int(hp["rank"]) if isinstance(hp.get("rank"), (int,float)) else hp.get("rank"),
                                  "is_long_tail": bool(hp.get("is_long_tail", False)),
                                  "attn_outproj": bool(hp.get("attn_outproj", False)),
                                  "mae_by_rank": hp.get("mae_by_rank") if isinstance(hp, dict) else None,
                                  "prev_rank": hp.get("prev_rank") if isinstance(hp, dict) else None,
                                  "stable_k": hp.get("stable_k") if isinstance(hp, dict) else None,
                                  "meal_diff_lambda_base": hp.get("meal_diff_lambda_base") if isinstance(hp, dict) else None,
                                  "val_meal_events": hp.get("val_meal_events") if isinstance(hp, dict) else None,
                                  "val_bolus_events": hp.get("val_bolus_events") if isinstance(hp, dict) else None,
                                  "pb_weight": hp.get("gates", {}).get("pb_weight", None) if isinstance(hp, dict) else None}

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
