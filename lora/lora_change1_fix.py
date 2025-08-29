#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
lora_change1_fix.py
===================
在 lora_change1.py 的基础上做了“稳健性补丁”，聚焦于：
1) 片段路由安全：打印每个 epoch 的路由命中率（bolus/meal/night/base），并把默认阈值调保守。
2) 一致性约束降权并延迟：CONSIS_LAMBDA=0.002，且从第 5 个 epoch 之后才启用。
3) 多头损失权重更保守：bolus:1.2, meal:1.1, night:1.0, base:1.0。
4) Huber 损失 δ 提高到 1.0，训练更稳。
5) 仿射 warm-start 放宽裁剪：a 不裁剪，b 仅限制在 ±10，避免锁死到边界。
其他：保留 v6_plus 的重加权/退火、长尾 rank 软约束与 bolus 差分损失。

用法：
    python lora_change1_fix.py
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
OUT_DIR       = "./lora_change1_fix"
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
ATTN_OUTPROJ_LORA = False  # 默认关闭；如需开启设 True

# Patient Embedding + FiLM
D_EMB = 32
FILM_GAMMA_SCALE = 0.1
BETA_L2 = 1e-5

# 片段多头权重（更保守）
HEAD_W_BOLUS = 1.2
HEAD_W_MEAL  = 1.1
HEAD_W_NIGHT = 1.0
HEAD_W_BASE  = 1.0

# 一致性约束（降权 & 延迟启用）
CONSIS_LAMBDA = 0.002
CONSIS_WARMUP_EPOCH = 5  # 第5个epoch开始再启用一致性约束

# 评估切片与路由阈值（更保守）
MEAL_TH, BOLUS_TH = 0.5, 0.5
NIGHT_HOURS = (0, 6)
LOW_THR, HIGH_THR = 3.9, 13.9

# 事件/极值权重（支持退火） —— 继承 v6_plus
WEIGHT_ANNEAL = True
W_LOW   = 0.6
W_HIGH  = 0.5
W_MEAL_MAX,  W_MEAL_MIN  = 0.25, 0.20
W_BOLUS_MAX, W_BOLUS_MIN = 0.55, 0.40
W_NIGHT = 0.2

# 校准正则（单段仿射）
LAMBDA_A = 0.02
LAMBDA_B = 0.02

# Huber（SmoothL1）主损失 delta（更大更稳）
HUBER_DELTA = 1.0

# r=0 对照（短训）
R0_EPOCHS   = 12
R0_PATIENCE = 3
R0_LR       = LR

# 动态 rank 搜索（短训阶段）
RANK_SCREEN   = [8, 16, 32]
SCREEN_EPOCHS = 12
SCREEN_PATIENCE = 3

# 最终长训
FINAL_EPOCHS   = GLOBAL_EPOCHS
FINAL_PATIENCE = GLOBAL_PATIENCE

# ============ v6_plus：长尾识别与 Rank 约束（保留） ============
LONGTAIL_N_TRAIN_THR = 4000
R0_MAE_LONGTAIL      = 1.05
LONGTAIL_IMPROVE_GAP_THR = 0.010
NONLONG_DELTA_TARGET = 0.008
LONGTAIL_DELTA_TARGET = 0.005
RANK_CAP_NON_LONGTAIL = 16

# ============ v6_plus：事件差分损失（保留） ============
BOLUS_DIFF_LAMBDA = 0.20
BOLUS_DIFF_MARGIN = 0.05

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
    def __init__(self, X, y_std=None, y_mm=None):
        self.X = X.astype(np.float32)
        self.y_std = None if y_std is None else y_std.astype(np.float32)
        self.y_mm  = y_mm.astype(np.float32) if y_mm is not None else None
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx):
        item = {"X": self.X[idx]}
        if self.y_std is not None: item["y_std"] = self.y_std[idx]
        if self.y_mm  is not None: item["y_mm"]  = self.y_mm[idx]
        return item

# ================== 模型：Backbone + FiLM + 多头 ==================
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

class PatientFiLM(nn.Module):
    """每层后施加 FiLM：h = (1 + s·tanh(Wγ e)) ⊙ h + Wβ e"""
    def __init__(self, n_patients: int, d_emb: int, d_model: int, n_layers: int, scale: float = 0.1):
        super().__init__()
        self.emb = nn.Embedding(n_patients, d_emb)
        self.gamma_mlps = nn.ModuleList([nn.Linear(d_emb, d_model) for _ in range(n_layers)])
        self.beta_mlps  = nn.ModuleList([nn.Linear(d_emb, d_model) for _ in range(n_layers)])
        self.scale = float(scale)
        for g in self.gamma_mlps:
            nn.init.zeros_(g.weight); nn.init.zeros_(g.bias)
        for b in self.beta_mlps:
            nn.init.zeros_(b.weight); nn.init.zeros_(b.bias)
    def forward_layer(self, h: torch.Tensor, pid_idx: torch.Tensor, layer_idx: int):
        e = self.emb(pid_idx)  # [B, d_emb]
        gamma = 1.0 + self.scale * torch.tanh(self.gamma_mlps[layer_idx](e))  # [B, D]
        beta  = self.beta_mlps[layer_idx](e)                                   # [B, D]
        gamma = gamma.unsqueeze(1)  # [B, 1, D]
        beta  = beta.unsqueeze(1)   # [B, 1, D]
        return h * gamma + beta
    def beta_params(self):
        for b in self.beta_mlps:
            for p in b.parameters():
                yield p
    def gamma_params(self):
        for g in self.gamma_mlps:
            for p in g.parameters():
                yield p

class SliceHeads(nn.Module):
    """四个小头：base / meal / bolus / night"""
    def __init__(self, d_model: int):
        super().__init__()
        self.base  = nn.Linear(d_model, 1)
        self.meal  = nn.Linear(d_model, 1)
        self.bolus = nn.Linear(d_model, 1)
        self.night = nn.Linear(d_model, 1)
        for m in [self.base, self.meal, self.bolus, self.night]:
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, z: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "base":  self.base(z).squeeze(-1),
            "meal":  self.meal(z).squeeze(-1),
            "bolus": self.bolus(z).squeeze(-1),
            "night": self.night(z).squeeze(-1),
        }

class Backbone(nn.Module):
    def __init__(self, c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER,
                 dim_ff=FFN_DIM, dropout=DROPOUT, pool="mean",
                 n_patients: int = 1, d_emb: int = D_EMB):
        super().__init__()
        self.proj = nn.Linear(c_in, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=dim_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.pos = PositionalEncoding(d_model, max_len=24)
        self.pool = pool
        self.heads = SliceHeads(d_model)
        # Patient FiLM
        self.n_layers = num_layers
        self.film = PatientFiLM(n_patients=n_patients, d_emb=d_emb, d_model=d_model, n_layers=num_layers, scale=FILM_GAMMA_SCALE)
    def encode(self, x: torch.Tensor, pid_idx: torch.Tensor) -> torch.Tensor:
        h = self.proj(x)
        h = self.pos(h)
        for i, layer in enumerate(self.encoder.layers):
            h = layer(h)
            h = self.film.forward_layer(h, pid_idx, i)
        z = h.mean(dim=1) if self.pool == "mean" else h[:, -1, :]
        return z
    def forward_heads(self, x: torch.Tensor, pid_idx: torch.Tensor) -> Dict[str, torch.Tensor]:
        z = self.encode(x, pid_idx)
        return self.heads(z)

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

def inject_lora_into_backbone(model: Backbone, r: int, alpha=LORA_ALPHA, dropout=LORA_DROPOUT, attn_outproj: bool = ATTN_OUTPROJ_LORA):
    # 将 LoRA 注入到 proj / FFN（线性1/2），必要时可选 attn_out_proj
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")
    def _to_dev(m): m.to(model_device); return m
    model.proj = _to_dev(LoRAAdapter(model.proj, r, alpha, dropout))
    for layer in model.encoder.layers:
        layer.linear1 = _to_dev(LoRAAdapter(layer.linear1, r, alpha, dropout))
        layer.linear2 = _to_dev(LoRAAdapter(layer.linear2, r, alpha, dropout))
        if attn_outproj:
            layer.self_attn.out_proj = _to_dev(LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout))
    return model

# BitFit：解冻最后层 LN bias
def enable_bitfit_biases(model: Backbone) -> List[Tuple[str, torch.nn.Parameter]]:
    trained = []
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
def select_slice_prediction(preds: Dict[str, torch.Tensor], X: torch.Tensor) -> torch.Tensor:
    """规则路由：bolus > meal > night > base"""
    y = preds["base"]
    xm = X[:, -1, :]
    # night
    hours = torch.atan2(xm[:,20], xm[:,21])
    hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
    m_n = ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1]))
    y = torch.where(m_n, preds["night"], y)
    # meal
    m_m = (xm[:,18] > MEAL_TH)
    y = torch.where(m_m, preds["meal"], y)
    # bolus
    m_b = (xm[:,19] > BOLUS_TH)
    y = torch.where(m_b, preds["bolus"], y)
    return y

@torch.no_grad()
def infer_batches(model, calib, dl, device, pidx: int):
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    for batch in dl:
        X = batch["X"].to(device)
        y = batch.get("y_mm", batch.get("y")).cpu().numpy()
        pid_idx_vec = torch.full((X.size(0),), int(pidx), dtype=torch.long, device=X.device)
        preds = model.forward_heads(X, pid_idx_vec)
        preds = {k: calib(v) for k, v in preds.items()}
        pred = select_slice_prediction(preds, X).detach().cpu().numpy()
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
def evaluate(model, calib, dl, device, pidx: int, ema_obj: 'EMA' = None):
    # 与原版保持一致：通过“包装器”名空间避免 EMA 名称不匹配导致报错（相当于 no-op，但不影响评估）
    if ema_obj is not None:
        class Wrap(nn.Module):
            def __init__(self, m, c): super().__init__(); self.m=m; self.c=c
        w = Wrap(model, calib)
        ema_obj.apply(w)
        y, p, meal, bolus, hsin, hcos = infer_batches(model, calib, dl, device, pidx=pidx)
        ema_obj.restore(w)
        return metrics_by_slices(y, p, meal, bolus, hsin, hcos), y, p, meal, bolus, atan2_to_hour(hsin, hcos)
    else:
        y, p, meal, bolus, hsin, hcos = infer_batches(model, calib, dl, device, pidx=pidx)
        return metrics_by_slices(y, p, meal, bolus, hsin, hcos), y, p, meal, bolus, atan2_to_hour(hsin, hcos)

# v6_plus：更看重 post_bolus 的复合口径（保留）
def composite_val_score(m: Dict[str, Dict[str, float]]) -> float:
    ov = m["overall"]["MAE"]
    pb = _safe_val(m.get("post_bolus", {}).get("MAE", ov), ov)
    nt = _safe_val(m.get("night", {}).get("MAE", ov), ov)
    return 0.45*ov + 0.30*pb + 0.25*nt

# 退火
def cosine_anneal(start, end, t, T):
    if T <= 1: return end
    return end + 0.5*(start-end)*(1 + math.cos(math.pi * min(t,T)/T))

# =============== 训练（单配置） ===============
def train_patient_with_cfg(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                           Xtr, ytr_mm, Xva, yva_mm, Xte, yte_mm,
                           pid: str, pidx: int, device: torch.device,
                           lora_rank: int, epochs: int, patience: int,
                           lr: float, slice_focus: bool, screen_mode: bool=False):

    # 归一化（标签）
    mu = float(np.mean(ytr_mm)); sigma = float(np.std(ytr_mm)); sigma = 1.0 if sigma <= 1e-6 else sigma
    ytr_std = (ytr_mm - mu) / sigma

    dl_tr = DataLoader(NPZWindowDataset(Xtr, y_std=ytr_std, y_mm=ytr_mm), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, y_mm=yva_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, y_mm=yte_mm),                 batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 模型
    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"], num_layers=backbone_cfg["n_layer"],
                     dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"], n_patients=backbone_cfg["n_patients"], d_emb=backbone_cfg["d_emb"])
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank)
    model.to(device)

    # 冻结主干；训练 LoRA + FiLM + 多头 + BitFit + 校准
    for p in model.parameters(): p.requires_grad = False

    # 解冻 LoRA
    lora_named = [(n,p) for n,p in model.named_parameters() if ("lora_A" in n or "lora_B" in n)]
    for _, p in lora_named: p.requires_grad = True

    # 解冻多头（全部权重）
    head_params = list(model.heads.parameters())
    for p in head_params: p.requires_grad = True

    # BitFit（最后层 LN 的 bias）
    bias_named = enable_bitfit_biases(model)

    # 解冻 FiLM（区分 γ/β 分支以施加不同 weight decay）
    for p in model.film.parameters(): p.requires_grad = True
    film_gamma_params = list(model.film.gamma_params())
    film_beta_params  = list(model.film.beta_params())

    calib = Affine1D().to(device)

    # 优化器参数组
    opt = torch.optim.AdamW([
        {"params": [p for _,p in lora_named],     "lr": lr,         "weight_decay": WEIGHT_DECAY},
        {"params": [p for _,p in bias_named],     "lr": lr * 0.1,   "weight_decay": 0.0},
        {"params": head_params,                   "lr": lr * 0.5,   "weight_decay": 0.0},
        {"params": film_gamma_params,             "lr": lr * 0.5,   "weight_decay": 0.0},
        {"params": film_beta_params,              "lr": lr * 0.5,   "weight_decay": BETA_L2},
        {"params": calib.parameters(),            "lr": lr * 0.5,   "weight_decay": 0.0},
    ], weight_decay=0.0)

    # Huber（SmoothL1）主损失：delta=1.0（标准化空间）
    crit = nn.SmoothL1Loss(beta=HUBER_DELTA, reduction="none")
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=1/3, patience=2, min_lr=1e-5)

    # EMA：追踪 LoRA + BitFit + 多头 + FiLM + 校准
    ema_named = lora_named + bias_named + \
                [(f"heads.{n}", p) for n,p in model.heads.named_parameters()] + \
                [(f"film.{n}", p)  for n,p in model.film.named_parameters()] + \
                [(f"calib.{n}", p) for n,p in calib.named_parameters()]
    ema = EMA(ema_named, decay=0.995)

    best_score = float("inf"); best_sd = None; best_calib_sd = None
    best_epoch = -1; no_improve = 0

    # 预热仿射（放宽裁剪：a 不裁剪，b ∈ [-10,10]）
    @torch.no_grad()
    def warm_start():
        model.eval()
        idx = np.arange(len(Xtr))
        if len(idx) > 6000: np.random.shuffle(idx); idx = idx[:6000]
        xs = torch.from_numpy(Xtr[idx]).to(device)
        pvec = torch.full((xs.size(0),), int(pidx), dtype=torch.long, device=xs.device)
        z = model.encode(xs, pvec)
        base = model.heads.base(z).detach().cpu().numpy()
        y = ytr_mm[idx].astype(np.float64)
        mx, my = base.mean(), y.mean()
        varx = np.var(base) + 1e-6
        a = float(np.mean((base-mx)*(y-my)) / varx)
        b = float(my - a*mx)
        b = float(np.clip(b, -10.0, 10.0))  # 仅对 b 裁剪，a 不裁剪
        calib.a.data.fill_(a); calib.b.data.fill_(b)
        print(f"[warm-start] {pid} r={lora_rank}: a={a:.3f}, b={b:.3f}")
    warm_start()

    def log_route_ratio(split_name, count_b, count_m, count_n, count_o, total):
        rb = 100.0 * count_b / max(1, total)
        rm = 100.0 * count_m / max(1, total)
        rn = 100.0 * count_n / max(1, total)
        ro = 100.0 * count_o / max(1, total)
        print(f"[route] {pid} {split_name}: bolus={rb:.1f}% meal={rm:.1f}% night={rn:.1f}% base={ro:.1f}% (N={total})")

    for epoch in range(1, epochs+1):
        model.train(); calib.train()
        # 权重退火
        if WEIGHT_ANNEAL and not screen_mode:
            w_meal  = cosine_anneal(W_MEAL_MAX,  W_MEAL_MIN,  epoch-1, epochs)
            w_bolus = cosine_anneal(W_BOLUS_MAX, W_BOLUS_MIN, epoch-1, epochs)
        else:
            w_meal, w_bolus = W_MEAL_MIN, W_BOLUS_MIN

        # 统计路由命中率
        total_cnt = bol_cnt = meal_cnt = nig_cnt = base_cnt = 0

        for batch_idx, batch in enumerate(dl_tr):
            X = batch["X"].to(device)
            y_std = batch["y_std"].to(device)
            y_mm  = batch["y_mm"].to(device)
            pid_idx_vec = torch.full((X.size(0),), int(pidx), dtype=torch.long, device=X.device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                preds = model.forward_heads(X, pid_idx_vec)
                preds = {k: calib(v) for k, v in preds.items()}

                xm = X[:, -1, :]
                m_b = (xm[:, 19] > BOLUS_TH)
                m_m = (xm[:, 18] > MEAL_TH) & (~m_b)
                hours = torch.atan2(xm[:,20], xm[:,21])
                hours = torch.where(hours < 0, hours + 2*math.pi, hours) / (2*math.pi) * 24.0
                m_n = ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])) & (~m_b) & (~m_m)
                m_o = ~(m_b | m_m | m_n)

                # 训练集中统计一次命中率
                total_cnt += X.size(0)
                bol_cnt   += int(m_b.sum().item())
                meal_cnt  += int(m_m.sum().item())
                nig_cnt   += int(m_n.sum().item())
                base_cnt  += int(m_o.sum().item())

                # 样本权重（继承 v6_plus）
                w = torch.ones_like(y_std)
                w = w + w_meal  * (xm[:, 18] > MEAL_TH).float()
                w = w + w_bolus * (xm[:, 19] > BOLUS_TH).float()
                w = w + W_NIGHT * ((hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])).float()
                w = w + W_LOW   * (y_mm < LOW_THR).float()
                w = w + W_HIGH  * (y_mm >= HIGH_THR).float()

                # 头部加权损失（标准化空间）
                def head_loss(hname, mask, coef):
                    if mask.any():
                        pred_std = (preds[hname] - mu) / float(sigma)
                        l = crit(pred_std[mask], y_std[mask])
                        lw = (l * (float(sigma) * w[mask])).mean()
                        return coef * lw
                    return 0.0

                loss_sum = head_loss("bolus", m_b, HEAD_W_BOLUS) \
                         + head_loss("meal",  m_m, HEAD_W_MEAL) \
                         + head_loss("night", m_n, HEAD_W_NIGHT) \
                         + head_loss("base",  m_o, HEAD_W_BASE)

                # 一致性约束（延迟启用）
                if (epoch >= CONSIS_WARMUP_EPOCH) and (CONSIS_LAMBDA > 0):
                    base_std = (preds["base"] - mu) / float(sigma)
                    cons = 0.0
                    for name, m in [("bolus", ~m_b), ("meal", ~m_m), ("night", ~m_n)]:
                        p_std = (preds[name] - mu) / float(sigma)
                        cons = cons + ((p_std[m] - base_std[m])**2).mean() if m.any() else cons
                    cons_loss = CONSIS_LAMBDA * cons
                else:
                    cons_loss = 0.0

                # 仿射正则（保留）
                reg_loss  = LAMBDA_A * (calib.a - 1.0)**2 + LAMBDA_B * (calib.b**2)

                # 事件差分损失（保留）
                y_final = select_slice_prediction(preds, X)
                err_mm = torch.abs(y_final - y_mm)
                m_nb = ~m_b
                if m_b.any() and m_nb.any():
                    mae_b  = err_mm[m_b].mean()
                    mae_nb = err_mm[m_nb].mean()
                    diff = torch.relu((mae_b - mae_nb) - BOLUS_DIFF_MARGIN)
                    diff_loss = BOLUS_DIFF_LAMBDA * diff
                else:
                    diff_loss = 0.0

                loss = loss_sum + cons_loss + reg_loss + diff_loss

            torch.nn.utils.clip_grad_norm_(
                [p for _,p in lora_named] + [p for _,p in bias_named] + head_params + list(model.film.parameters()) + list(calib.parameters()),
                CLIP_NORM
            )
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            ema.update(ema_named)

        # 打印训练集路由命中率
        log_route_ratio("train", bol_cnt, meal_cnt, nig_cnt, base_cnt, total_cnt)

        # 验证（EMA）
        model.eval(); calib.eval()
        m_val, *_ = evaluate(model, calib, dl_va, device, pidx=pidx, ema_obj=ema)
        score = composite_val_score(m_val) if slice_focus else m_val["overall"]["MAE"]
        scheduler.step(score)

        # 早停
        if score + 1e-6 < best_score:
            best_score = score; best_epoch = epoch; no_improve = 0
            best_sd = {k: v.detach().cpu() for k, v in model.state_dict().items()
                       if ("lora_A" in k or "lora_B" in k or k.startswith("heads.") or k.startswith("film."))}
            best_calib_sd = {k: v.detach().cpu() for k, v in calib.state_dict().items()}
        else:
            no_improve += 1
            if no_improve >= patience: break

    # 加载最佳
    if best_sd is not None:
        msd = model.state_dict(); msd.update(best_sd); model.load_state_dict(msd, strict=False)
    if best_calib_sd is not None:
        calib.load_state_dict(best_calib_sd, strict=True)

    # 最终评估（EMA）
    m_val, yv, pv, me_v, bo_v, hr_v = evaluate(model, calib, dl_va, device, pidx=pidx, ema_obj=ema)
    m_tst, yt, pt, me_t, bo_t, hr_t = evaluate(model, calib, dl_te, device, pidx=pidx, ema_obj=ema)

    # 可选保存
    if SAVE_LORA_WEIGHTS and best_sd is not None:
        torch.save(best_sd,       os.path.join(OUT_DIR, f"lora_film_heads_{pid}_r{lora_rank}.pt"))
        torch.save(best_calib_sd, os.path.join(OUT_DIR, f"affine_{pid}.pt"))

    hp = {"rank": lora_rank, "epochs": best_epoch if best_epoch>0 else epochs,
          "patience": patience, "mu": mu, "sigma": sigma, "lr": lr,
          "best_score": best_score, "anneal": WEIGHT_ANNEAL,
          "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                       "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT},
          "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
          "ema": 0.995,
          "loss": {"huber_delta": HUBER_DELTA, "consistency": CONSIS_LAMBDA,
                   "bolus_diff_lambda": BOLUS_DIFF_LAMBDA, "bolus_diff_margin": BOLUS_DIFF_MARGIN},
          "film": {"d_emb": D_EMB, "gamma_scale": FILM_GAMMA_SCALE, "beta_l2": BETA_L2},
          "heads": {"w_bolus": HEAD_W_BOLUS, "w_meal": HEAD_W_MEAL, "w_night": HEAD_W_NIGHT, "w_base": HEAD_W_BASE},
          "consistency_warmup_epoch": CONSIS_WARMUP_EPOCH,
          "route_thresholds": {"meal_th": MEAL_TH, "bolus_th": BOLUS_TH, "night_hours": NIGHT_HOURS}}
    preds_val = (yv, pv, me_v, bo_v, hr_v)
    preds_tst = (yt, pt, me_t, bo_t, hr_t)
    return m_val, m_tst, preds_val, preds_tst, hp

# =============== 动态 rank 选择（核心） ===============
def dynamic_rank_training(model_base_sd: Dict[str, torch.Tensor], backbone_cfg: Dict,
                          Xtr, ytr, Xva, yva, Xte, yte,
                          pid: str, pidx: int, device: torch.device):
    n_train = int(len(Xtr))

    # 1) r=0 对照（短训）
    mv_r0, mt_r0, *_ = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr, Xva, yva, Xte, yte,
        pid, pidx, device, lora_rank=0, epochs=R0_EPOCHS, patience=R0_PATIENCE, lr=R0_LR,
        slice_focus=False, screen_mode=True
    )
    r0_mae = mv_r0["overall"]["MAE"]

    # 2) 预筛多 rank（短训）
    screen_records = []
    mae_by_rank: Dict[int, float] = {}
    for r in RANK_SCREEN:
        mv, *_ = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr, Xva, yva, Xte, yte,
            pid, pidx, device, lora_rank=r, epochs=SCREEN_EPOCHS, patience=SCREEN_PATIENCE, lr=LR,
            slice_focus=False, screen_mode=True
        )
        score = float(mv["overall"]["MAE"])
        mae_by_rank[r] = score
        screen_records.append({"rank": r, "val_mae": score})

    # 改进量
    imp = {r: r0_mae - mae_by_rank.get(r, 1e9) for r in RANK_SCREEN}

    # 长尾判别
    is_long_tail = (n_train < LONGTAIL_N_TRAIN_THR) \
        or (r0_mae > R0_MAE_LONGTAIL) \
        or ((imp.get(32,0) - max(imp.get(8,0), imp.get(16,0))) > LONGTAIL_IMPROVE_GAP_THR)

    # 3) 选 rank + 最终长训
    if not is_long_tail:
        if imp.get(8, -1)  >= NONLONG_DELTA_TARGET: chosen_rank = 8
        elif imp.get(16,-1) >= NONLONG_DELTA_TARGET: chosen_rank = 16
        elif imp.get(32,-1) >= NONLONG_DELTA_TARGET: chosen_rank = 16
        else: chosen_rank = 8
    else:
        best_rank = min(mae_by_rank, key=lambda r: mae_by_rank[r])
        chosen_rank = best_rank if max(imp.values()) >= LONGTAIL_DELTA_TARGET else 32

    mv, mt, preds_val, preds_tst, hp = train_patient_with_cfg(
        model_base_sd, backbone_cfg,
        Xtr, ytr, Xva, yva, Xte, yte,
        pid, pidx, device, lora_rank=chosen_rank, epochs=FINAL_EPOCHS, patience=FINAL_PATIENCE, lr=LR,
        slice_focus=True, screen_mode=False
    )

    return (mv, mt, preds_val, preds_tst, {**hp, "is_long_tail": bool(is_long_tail), "n_train": n_train, "r0_mae": float(r0_mae),
            "screen": {"imp": imp}}, mv_r0, mt_r0, screen_records)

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

    # 患者列表与索引映射
    all_pids = sorted(set(pid_tr.tolist()) | set(pid_va.tolist()) | set(pid_te.tolist()), key=lambda x: norm_pid_to_int(x))
    pid2idx = {str(pid): i for i, pid in enumerate(all_pids)}
    n_patients = len(all_pids)

    backbone_cfg = {"d_model": D_MODEL, "n_head": N_HEAD, "n_layer": N_LAYER, "ffn": FFN_DIM, "dropout": DROPOUT,
                    "n_patients": n_patients, "d_emb": D_EMB}

    # 载入共享主干权重
    base = Backbone(c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER,
                    dim_ff=FFN_DIM, dropout=DROPOUT, n_patients=n_patients, d_emb=D_EMB)
    sd = torch.load(BACKBONE_CKPT, map_location="cpu")
    base.load_state_dict(sd, strict=False)  # 仅加载共享部分
    base_sd = base.state_dict()

    metrics = {"cfg": {
                    "seed": SEED, "batch_size": BATCH_SIZE, "lr": LR, "wd": WEIGHT_DECAY,
                    "clip_norm": CLIP_NORM, "screen_epochs": SCREEN_EPOCHS, "final_epochs": FINAL_EPOCHS,
                    "patience": {"screen": SCREEN_PATIENCE, "final": FINAL_PATIENCE, "r0": R0_PATIENCE},
                    "backbone": {"d_model": D_MODEL, "n_head": N_HEAD, "n_layer": N_LAYER, "ffn": FFN_DIM, "dropout": DROPOUT},
                    "ranks": RANK_SCREEN,
                    "weights": {"low": W_LOW, "high": W_HIGH, "meal_max": W_MEAL_MAX, "meal_min": W_MEAL_MIN,
                                 "bolus_max": W_BOLUS_MAX, "bolus_min": W_BOLUS_MIN, "night": W_NIGHT, "anneal": WEIGHT_ANNEAL},
                    "reg": {"lambda_a": LAMBDA_A, "lambda_b": LAMBDA_B},
                    "ema": 0.995, "attn_outproj_lora": ATTN_OUTPROJ_LORA,
                    "run_id": RUN_ID,
                    "film": {"n_patients": n_patients, "d_emb": D_EMB, "gamma_scale": FILM_GAMMA_SCALE, "beta_l2": BETA_L2},
                    "heads": {"w_bolus": HEAD_W_BOLUS, "w_meal": HEAD_W_MEAL, "w_night": HEAD_W_NIGHT, "w_base": HEAD_W_BASE},
                    "loss": {"huber_delta": HUBER_DELTA, "consistency": CONSIS_LAMBDA, "consistency_warmup_epoch": CONSIS_WARMUP_EPOCH},
                    "route_thresholds": {"meal_th": MEAL_TH, "bolus_th": BOLUS_TH, "night_hours": NIGHT_HOURS},
                    "v6_plus": {"rank_cap_non_longtail": RANK_CAP_NON_LONGTAIL,
                                 "longtail_n_train_thr": LONGTAIL_N_TRAIN_THR,
                                 "r0_mae_longtail": R0_MAE_LONGTAIL,
                                 "longtail_improve_gap_thr": LONGTAIL_IMPROVE_GAP_THR,
                                 "nonlong_delta_target": NONLONG_DELTA_TARGET,
                                 "longtail_delta_target": LONGTAIL_DELTA_TARGET,
                                 "bolus_diff_lambda": BOLUS_DIFF_LAMBDA,
                                 "bolus_diff_margin": BOLUS_DIFF_MARGIN}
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
            pid=str(pid), pidx=pid2idx[str(pid)], device=device
        )

        metrics["per_patient"][str(pid)] = {
            "N": {"train": int(mtr.sum()), "val": int(mva.sum()), "test": int(mte.sum())},
            "hparams": hp, "val": mv, "test": mt, "r0_val": mv_r0, "r0_test": mt_r0
        }
        results_rank[str(pid)] = {"screen": screen_records, "chosen_rank": int(hp["rank"]) if isinstance(hp.get("rank"), (int,float)) else hp.get("rank"),
                                   "is_long_tail": bool(hp.get("is_long_tail", False))}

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
