#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段2：冻结共享主干 + LoRA 逐患者微调 — 长尾增益补丁版
改进点：
1) 按人自适应 LoRA rank/训练步数（对 P01/P05/P06/P21 强化 r=16,E=50,patience=10；样本少者保守）
2) 极小幅 BitFit（仅 head.bias 与最后一层 LayerNorm.bias）
3) 逐患者目标标准化（训练拟合 z-score，评估/早停在 mmol/L 尺度）

产物：
- ./lora/metrics_lora.json
- ./lora/preds_lora.csv
- （可选）./lora/lora_<pid>.pt
"""

import os, math, json, random
import numpy as np
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ========= 路径与全局默认超参（可按需调整） =========
NPZ_PATH = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
OUT_DIR  = "./lora_update1"
BACKBONE_CKPT = "./backbone/backbone_best.pt"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 512
GLOBAL_EPOCHS = 30           # 基准值（个体会覆盖）
GLOBAL_PATIENCE = 5
LR = 3e-4
WEIGHT_DECAY = 0.0
CLIP_NORM = 1.0
USE_AMP = True
CLIP_PRED = (2.0, 25.0)
SAVE_LORA_WEIGHTS = True
DEBUG_DEVICE = False

# LoRA 基准配置（个体会覆盖 rank）
BASE_LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# 评估切片一致性
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)

# 与阶段1一致的骨干结构
D_MODEL = 64
N_HEAD  = 4
N_LAYER = 4
FFN_DIM = 256
DROPOUT = 0.1

# ========= 实用函数 =========
def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True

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

def norm_pid_to_int(pid) -> int:
    s = str(pid)
    digits = "".join(ch for ch in s if ch.isdigit())
    return int(digits) if digits else -1

# ========= 数据集 =========
class NPZWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, pid=None, t=None):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)
        self.pid = pid
        self.t = t
    def __len__(self): return self.X.shape[0]
    def __getitem__(self, idx: int):
        item = {"X": self.X[idx], "y": self.y[idx]}
        if self.pid is not None: item["pid"] = self.pid[idx]
        if self.t   is not None: item["t"]   = self.t[idx]
        return item

# ========= 模型 =========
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
        self.head = nn.Linear(d_model, 1)  # 默认带bias=True

    def forward(self, x):  # (B,T,C)
        h = self.proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = h.mean(dim=1) if self.pool == "mean" else h[:, -1, :]
        return self.head(h).squeeze(-1)

# ========= LoRA 适配器与注入 =========
class LoRAAdapter(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
        assert isinstance(linear, nn.Linear)
        self.linear = linear
        for p in self.linear.parameters():  # 冻结原始线性层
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

    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None:
            return out
        if DEBUG_DEVICE:
            print("x.device:", x.device, "| lora_A:", self.lora_A.weight.device, "| lora_B:", self.lora_B.weight.device)
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

    # 暴露 Linear 接口
    @property
    def weight(self): return self.linear.weight
    @property
    def bias(self):   return self.linear.bias
    @property
    def in_features(self):  return self.linear.in_features
    @property
    def out_features(self): return self.linear.out_features

def inject_lora_into_backbone(model: Backbone, r=BASE_LORA_RANK, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
    model.proj = LoRAAdapter(model.proj, r, alpha, dropout)
    for layer in model.encoder.layers:
        layer.self_attn.out_proj = LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout)
        layer.linear1 = LoRAAdapter(layer.linear1, r, alpha, dropout)
        layer.linear2 = LoRAAdapter(layer.linear2, r, alpha, dropout)
    # 注意：head 默认冻结（稍后 BitFit 放开 bias）
    for p in model.head.parameters():
        p.requires_grad = False
    return model

def lora_parameters(model: nn.Module):
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            yield p

def freeze_all_params(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False

def enable_bitfit_biases(model: Backbone):
    """只放开 head.bias 与最后一层 LayerNorm 的 bias。"""
    # head.bias
    if getattr(model.head, "bias", None) is not None:
        model.head.bias.requires_grad = True
    # 最后一层 encoder layer 的 LayerNorm bias
    if hasattr(model.encoder, "layers") and len(model.encoder.layers) > 0:
        last = model.encoder.layers[-1]
        if hasattr(last, "norm1") and hasattr(last.norm1, "bias") and last.norm1.bias is not None:
            last.norm1.bias.requires_grad = True
        if hasattr(last, "norm2") and hasattr(last.norm2, "bias") and last.norm2.bias is not None:
            last.norm2.bias.requires_grad = True

def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}

def load_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor]):
    msd = model.state_dict()
    msd.update(sd)
    model.load_state_dict(msd, strict=False)

# ========= 评估（支持逐患者反标准化） =========
@torch.no_grad()
def infer_batches(model, dl, device, target_norm: Tuple[float, float] = None):
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    mu, sigma = (None, None) if target_norm is None else target_norm
    for batch in dl:
        X = batch["X"].to(device)
        y = batch["y"].cpu().numpy()
        pred = model(X).detach().cpu().numpy()  # 这时输出是 z 轴（若用了标准化）
        # 反标准化到 mmol/L
        if mu is not None and sigma is not None:
            pred = pred * sigma + mu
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

def evaluate(model, dl, device, target_norm=None):
    y, p, meal, bolus, hsin, hcos = infer_batches(model, dl, device, target_norm)
    return metrics_by_slices(y, p, meal, bolus, hsin, hcos), y, p

# ========= 逐患者自适应超参选择 =========
def choose_hparams_for_pid(pid_int: int, n_train: int):
    """返回 (lora_rank, epochs, patience)。规则：
       - 长尾困难人群：P01/P05/P06/P21 → r=16, E=50, patience=10
       - 样本偏少：n_train<300 → r=4, E=30, patience=7
                    300≤n_train<600 → r=6, E=30, patience=7
       - 指定样本少的个体（P11/P15）保持保守：r=8, E=30, patience=7
       - 其余：r=8, E=30, patience=5
    """
    hard_set = {1, 5, 6, 21}
    low_set_specific = {11, 15}

    if pid_int in hard_set:
        return 16, 50, 10
    if n_train < 300:
        return 4, 30, 7
    if n_train < 600:
        return 6, 30, 7
    if pid_int in low_set_specific:
        return 8, 30, 7
    return BASE_LORA_RANK, GLOBAL_EPOCHS, GLOBAL_PATIENCE

# ========= 逐患者训练（含 per-patient 标准化 + BitFit） =========
def train_one_patient(model_base_sd: Dict[str, torch.Tensor],
                      backbone_cfg: Dict,
                      Xtr, ytr, Xva, yva, Xte, yte,
                      pid: str, device: torch.device):

    # Per-patient 目标标准化
    mu = float(np.mean(ytr))
    sigma = float(np.std(ytr))
    if sigma <= 1e-6: sigma = 1.0  # 防止除0
    ytr_std = (ytr - mu) / sigma

    # 自适应超参
    pid_int = norm_pid_to_int(pid)
    lora_rank, epochs, patience = choose_hparams_for_pid(pid_int, len(ytr))

    dl_tr = DataLoader(NPZWindowDataset(Xtr, ytr_std), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, yva),     batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, yte),     batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 构建模型：载入主干 + 注入 LoRA + 冻结 + BitFit
    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"],
                     num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"]).to(device)
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank, alpha=LORA_ALPHA, dropout=LORA_DROPOUT)
    freeze_all_params(model)
    # 仅放开 LoRA 参数
    for p in lora_parameters(model):
        p.requires_grad = True
    # 启用极小 BitFit（head.bias + 最后一层LN.bias）
    enable_bitfit_biases(model)
    model.to(device)

    # 优化器/损失
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.SmoothL1Loss(beta=1.0)  # 在 z 轴上拟合
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))

    best_val = float("inf")
    best_lora_sd = None
    best_epoch = -1
    no_improve = 0

    for epoch in range(1, epochs+1):
        model.train()
        total_loss = 0.0; n_samples = 0

        for batch_idx, batch in enumerate(dl_tr):
            X = batch["X"].to(device)
            y = batch["y"].to(device)  # z 轴目标
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                pred = model(X)             # 模型输出是 mmol/L
                pred_std = (pred - mu) / sigma  # 标准化到 z-score
                loss = crit(pred_std, y)        # ✅ pred_std 与 y 同为 z-score
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(opt); scaler.update()
            total_loss += loss.detach().item() * X.size(0)
            n_samples += X.size(0)
            
            # 调试：首个 batch 打印尺度信息（确认后注释掉）
            if batch_idx == 0 and epoch == 1:
                print(f"[{pid}] Epoch {epoch} | pred(mm) range: {float(pred.min()):.2f}~{float(pred.max()):.2f} | pred_std range: {float(pred_std.min()):.2f}~{float(pred_std.max()):.2f}")

        # 验证：以 mmol/L 尺度 MAE 作为早停指标
        model.eval()
        with torch.no_grad():
            m_val, _yv, _pv = evaluate(model, dl_va, device, target_norm=None)
            val_mae = m_val["overall"]["MAE"]

        # print(f"[{pid}] Epoch {epoch:02d} | loss {total_loss/n_samples:.4f} | val_MAE(mm) {val_mae:.4f}")

        if val_mae + 1e-6 < best_val:
            best_val = val_mae
            best_epoch = epoch
            best_lora_sd = get_lora_state_dict(model)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                # print(f"[{pid}] Early stop at epoch {epoch} (best {best_epoch}, val_MAE={best_val:.4f})")
                break

    # 加载最佳 LoRA
    if best_lora_sd is not None:
        load_lora_state_dict(model, best_lora_sd)

    # 最终评估（mmol/L 尺度）
    m_val, yv, pv = evaluate(model, dl_va, device, target_norm=None)
    m_tst, yt, pt = evaluate(model, dl_te, device, target_norm=None)

    # 保存 LoRA 权重（可选）
    if SAVE_LORA_WEIGHTS and best_lora_sd is not None:
        torch.save(best_lora_sd, os.path.join(OUT_DIR, f"lora_{pid}_r{lora_rank}.pt"))

    return m_val, m_tst, (yv, pv), (yt, pt), {"rank": lora_rank, "epochs": epochs, "patience": patience, "mu": mu, "sigma": sigma}

# ========= 主流程 =========
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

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

    # 患者列表（取三段 union）
    pids = sorted(set(pid_tr.tolist()) | set(pid_va.tolist()) | set(pid_te.tolist()), key=lambda x: norm_pid_to_int(x))

    metrics = {
        "cfg": {
            "seed": SEED, "batch_size": BATCH_SIZE, "base_epochs": GLOBAL_EPOCHS, "base_patience": GLOBAL_PATIENCE,
            "lr": LR, "wd": WEIGHT_DECAY, "clip_norm": CLIP_NORM,
            "lora": {"base_rank": BASE_LORA_RANK, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT},
            "backbone": backbone_cfg
        },
        "per_patient": {},
        "aggregate": {}
    }
    rows_csv: List[dict] = []

    # 逐患者微调
    for pid in pids:
        mtr = (pid_tr == pid)
        mva = (pid_va == pid)
        mte = (pid_te == pid)
        if mtr.sum() == 0 or mva.sum() == 0 or mte.sum() == 0:
            continue

        mv, mt, (yv, pv), (yt, pt), hp = train_one_patient(
            base_sd, backbone_cfg,
            Xtr[mtr], ytr[mtr], Xva[mva], yva[mva], Xte[mte], yte[mte],
            pid=str(pid), device=device
        )

        metrics["per_patient"][str(pid)] = {
            "N": {"train": int(mtr.sum()), "val": int(mva.sum()), "test": int(mte.sum())},
            "hparams": hp,
            "val": mv, "test": mt
        }

        rows_csv += [{"pid": str(pid), "split": "val",  "y_true": float(a), "y_pred": float(b)} for a, b in zip(yv, pv)]
        rows_csv += [{"pid": str(pid), "split": "test", "y_true": float(a), "y_pred": float(b)} for a, b in zip(yt, pt)]

    # 聚合（micro：样本级；macro：先按人取overall再平均）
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
    pd.DataFrame(rows_csv).to_csv(os.path.join(OUT_DIR, "preds_lora.csv"), index=False)
    with open(os.path.join(OUT_DIR, "metrics_lora.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved:", os.path.join(OUT_DIR, "metrics_lora.json"))
    print("Saved:", os.path.join(OUT_DIR, "preds_lora.csv"))

if __name__ == "__main__":
    main()
