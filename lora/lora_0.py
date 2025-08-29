#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段2：冻结共享主干 + LoRA 逐患者微调（最小可运行）
产物：
- metrics_lora.json：逐患者与聚合（micro/macro）的 val/test 指标（overall/post_meal/post_bolus/night）
- preds_lora.csv：逐样本预测（便于论文图与进一步分析）
可选：保存每位患者的 LoRA 权重 lora_<pid>.pt（默认开启）
"""

import os, math, json, random, time
import numpy as np
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ========= 路径与超参 =========
NPZ_PATH = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
OUT_DIR  = "./lora"                            # 建议与阶段1同目录
BACKBONE_CKPT = "./backbone/backbone_best.pt"
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
BATCH_SIZE = 512
EPOCHS = 30
PATIENCE = 5
LR = 3e-4
WEIGHT_DECAY = 0.0          # LoRA 通常不需要WD，设 0 更稳
CLIP_NORM = 1.0
USE_AMP = True
CLIP_PRED = (2.0, 25.0)     # 仅用于评估/汇报阶段
SAVE_LORA_WEIGHTS = True
DEBUG_DEVICE = False         # 设备调试开关：True 时在 LoRA 前向中打印设备信息

# LoRA 配置（建议 r=8 起步；如过拟合可降 r）
LORA_RANK = 8
LORA_ALPHA = 16
LORA_DROPOUT = 0.05

# 评估切片一致性
MEAL_TH, BOLUS_TH = 0.3, 0.3
NIGHT_HOURS = (0, 6)

# ========= 与阶段1一致的骨干结构 =========
D_MODEL = 64
N_HEAD  = 4
N_LAYER = 4
FFN_DIM = 256
DROPOUT = 0.1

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
        return x + self.pe[:, :x.size(1), :]

class Backbone(nn.Module):
    def __init__(self, c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER,
                 dim_ff=FFN_DIM, dropout=DROPOUT, pool='mean'):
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

    def forward(self, x):  # x: (B,T,C)
        h = self.proj(x)
        h = self.pos(h)
        h = self.encoder(h)
        h = h.mean(dim=1) if self.pool == 'mean' else h[:, -1, :]
        return self.head(h).squeeze(-1)

# ========= LoRA 适配器（注入到 Linear） =========
class LoRAAdapter(nn.Module):
    def __init__(self, linear: nn.Linear, r: int, alpha: int, dropout: float):
        super().__init__()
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
            self.lora_A = None  # 关闭 LoRA

    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None:
            return out
        if DEBUG_DEVICE:
            # 调试：检查张量与参数所在设备
            print("x.device:", x.device)
            print("lora_A.weight.device:", self.lora_A.weight.device)
            print("lora_B.weight.device:", self.lora_B.weight.device)
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

    # 兼容性：暴露与 nn.Linear 一致的属性，供外部（如 MHA）直接访问
    @property
    def weight(self):
        return self.linear.weight

    @property
    def bias(self):
        return self.linear.bias

    @property
    def in_features(self):
        return self.linear.in_features

    @property
    def out_features(self):
        return self.linear.out_features

def inject_lora_into_backbone(model: Backbone, r=LORA_RANK, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
    # proj
    model.proj = LoRAAdapter(model.proj, r, alpha, dropout)
    # each encoder layer: self_attn.out_proj, linear1, linear2
    for layer in model.encoder.layers:
        layer.self_attn.out_proj = LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout)
        layer.linear1 = LoRAAdapter(layer.linear1, r, alpha, dropout)
        layer.linear2 = LoRAAdapter(layer.linear2, r, alpha, dropout)
    # 注意：不改 head（严格冻结）
    for p in model.head.parameters():
        p.requires_grad = False
    return model

def lora_parameters(model: nn.Module):
    for n, p in model.named_parameters():
        if "lora_A" in n or "lora_B" in n:
            yield p

def freeze_all_but_lora(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False
    for p in lora_parameters(model):
        p.requires_grad = True

def get_lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}

def load_lora_state_dict(model: nn.Module, sd: Dict[str, torch.Tensor]):
    msd = model.state_dict()
    msd.update(sd)
    model.load_state_dict(msd, strict=False)

# ========= 评估（与阶段1对齐） =========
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

def evaluate(model, dl, device):
    y, p, meal, bolus, hsin, hcos = infer_batches(model, dl, device)
    result = metrics_by_slices(y, p, meal, bolus, hsin, hcos), y, p
    if DEBUG_DEVICE:
        print(f"evaluate() returning {len(result)} values: {type(result)}")
        for i, v in enumerate(result):
            print(f"  [{i}]: {type(v)}")
    return result

# ========= 逐患者 LoRA 训练 =========
def train_one_patient(model_base_sd: Dict[str, torch.Tensor],
                      backbone_cfg: Dict,
                      Xtr, ytr, Xva, yva, Xte, yte,
                      pid: str, device: torch.device):
    # 1) 准备数据
    dl_tr = DataLoader(NPZWindowDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, yva), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, yte), batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 2) 构建模型并载入主干
    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"],
                     num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"]).to(device)
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, LORA_RANK, LORA_ALPHA, LORA_DROPOUT)
    freeze_all_but_lora(model)
    # 再次将模型整体迁移到 device，确保注入的 LoRA 层参数不留在 CPU
    model.to(device)

    # 3) 优化器/损失
    opt = torch.optim.AdamW(lora_parameters(model), lr=LR, weight_decay=WEIGHT_DECAY)
    crit = nn.SmoothL1Loss(beta=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))

    best_val = float("inf")
    best_lora_sd = None
    best_epoch = -1
    no_improve = 0

    # 4) 训练
    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0; n_samples = 0
        for batch in dl_tr:
            X = batch["X"].to(device); y = batch["y"].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(USE_AMP and device.type=="cuda")):
                pred = model(X)  # 训练不裁剪
                loss = crit(pred, y)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(opt); scaler.update()
            total_loss += loss.detach().item() * X.size(0)
            n_samples += X.size(0)

        # 验证（以 val MAE 早停）
        model.eval()
        with torch.no_grad():
            if DEBUG_DEVICE:
                print(f"[{pid}] Epoch {epoch}: About to call evaluate()")
            result = evaluate(model, dl_va, device)
            if DEBUG_DEVICE:
                print(f"[{pid}] Epoch {epoch}: evaluate() returned {len(result)} values")
            m_val, _y, _p = result
            val_mae = m_val["overall"]["MAE"]
        # print(f"[{pid}] Epoch {epoch:02d} | train_loss {total_loss/n_samples:.4f} | val_MAE {val_mae:.4f}")

        if val_mae + 1e-6 < best_val:
            best_val = val_mae
            best_epoch = epoch
            best_lora_sd = get_lora_state_dict(model)
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                # print(f"[{pid}] Early stop at epoch {epoch} (best {best_epoch}, val_MAE={best_val:.4f})")
                break

    # 5) 载入最佳 LoRA，并计算最终指标与预测
    if best_lora_sd is not None:
        load_lora_state_dict(model, best_lora_sd)

    model.eval()
    m_val, yv, pv = evaluate(model, dl_va, device)
    m_tst, yt, pt = evaluate(model, dl_te, device)

    # 保存 LoRA 权重（可选）
    if SAVE_LORA_WEIGHTS and best_lora_sd is not None:
        torch.save(best_lora_sd, os.path.join(OUT_DIR, f"lora_{pid}.pt"))

    return m_val, m_tst, (yv, pv), (yt, pt)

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

    # 载入主干权重
    backbone_cfg = {"d_model": D_MODEL, "n_head": N_HEAD, "n_layer": N_LAYER, "ffn": FFN_DIM, "dropout": DROPOUT}
    model_base = Backbone(c_in=24, d_model=D_MODEL, nhead=N_HEAD, num_layers=N_LAYER, dim_ff=FFN_DIM, dropout=DROPOUT)
    sd = torch.load(BACKBONE_CKPT, map_location="cpu")
    model_base.load_state_dict(sd, strict=True)
    model_base_sd = model_base.state_dict()  # 作为“冻结主干”的基底

    # 患者列表（取 union，避免某 split 缺少）
    assert pid_tr is not None and pid_va is not None and pid_te is not None, "需要 pid_* 三个键以进行逐患者微调"
    pids = sorted(set(pid_tr.tolist()) | set(pid_va.tolist()) | set(pid_te.tolist()))

    # 聚合器
    metrics = {
        "cfg": {
            "seed": SEED, "batch_size": BATCH_SIZE, "epochs": EPOCHS, "patience": PATIENCE,
            "lr": LR, "wd": WEIGHT_DECAY, "clip_norm": CLIP_NORM,
            "lora": {"rank": LORA_RANK, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT},
            "backbone": backbone_cfg
        },
        "per_patient": {},
        "aggregate": {}
    }
    rows_csv: List[dict] = []

    # 微调循环
    for pid in pids:
        mtr = (pid_tr == pid)
        mva = (pid_va == pid)
        mte = (pid_te == pid)
        if mtr.sum() == 0 or mva.sum() == 0 or mte.sum() == 0:
            # 跳过在某 split 没数据的患者（也可以选择只要有train就训，这里从严）
            continue

        mv, mt, (yv, pv), (yt, pt) = train_one_patient(
            model_base_sd, backbone_cfg,
            Xtr[mtr], ytr[mtr], Xva[mva], yva[mva], Xte[mte], yte[mte],
            pid=str(pid), device=device
        )
        metrics["per_patient"][str(pid)] = {
            "N": {"train": int(mtr.sum()), "val": int(mva.sum()), "test": int(mte.sum())},
            "val": mv, "test": mt
        }
        # 收集逐样本
        rows_csv += [{"pid": str(pid), "split": "val",  "y_true": float(a), "y_pred": float(b)} for a, b in zip(yv, pv)]
        rows_csv += [{"pid": str(pid), "split": "test", "y_true": float(a), "y_pred": float(b)} for a, b in zip(yt, pt)]

    # 计算聚合（micro：拼一起；macro：患者平均）
    def aggregate_from_rows(rows, split):
        y = np.array([r["y_true"] for r in rows if r["split"] == split], dtype=np.float32)
        p = np.array([r["y_pred"] for r in rows if r["split"] == split], dtype=np.float32)
        # 这里拿不到 meal/bolus/hour，聚合只给 overall
        return {"overall": {"MAE": mae(y, p), "RMSE": rmse(y, p), "R2": r2(y, p)}}

    metrics["aggregate"]["val_micro"]  = aggregate_from_rows(rows_csv, "val")
    metrics["aggregate"]["test_micro"] = aggregate_from_rows(rows_csv, "test")

    # macro：按 per_patient 的 overall 做均值
    def macro_avg(per_patient: Dict, split: str):
        ms = []
        for pid, rec in per_patient.items():
            if split in rec and "overall" in rec[split]:
                ms.append(rec[split]["overall"])
        if not ms:
            return {}
        # 对齐键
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
