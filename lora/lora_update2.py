#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段2：冻结共享主干 + LoRA 逐患者微调 — 长尾增益补丁（网格版）
改进已落实：
1) 长尾 rank/步数网格（仅对 P05/P21）：r∈{8,12,16,24}，E≤60，patience=10，选择验证集最佳组合
2) 分段正则化（长尾专用）：早停指标改为加权验证 MAE = 0.5*overall + 0.25*post_bolus + 0.25*night（NaN 回退 overall），
   且学习率略降（×0.5），另设更严的分段早停（slice_patience=6）
3) 只汇总本次 run：启动时清理旧文件；写出带 run_id 的 JSON/CSV；可设置评测白名单与固定随机种子

保持：z-score 目标（训练）、评估在 mmol/L 尺度；仅 BitFit(bias)；评估切片与阶段1/基线一致。
"""

import os, math, json, random, time, shutil
import numpy as np
from typing import Dict, Tuple, List

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ========= 路径与全局默认超参 =========
NPZ_PATH     = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
OUT_DIR      = "./lora_update2"
BACKBONE_CKPT= "./backbone/backbone_best.pt"
os.makedirs(OUT_DIR, exist_ok=True)

# —— 仅本次 run 的输出（避免读到旧坏值）——
RUN_ID = time.strftime("%Y%m%d-%H%M%S")
METRICS_JSON = os.path.join(OUT_DIR, f"metrics_lora_{RUN_ID}.json")
PREDS_CSV    = os.path.join(OUT_DIR, f"preds_lora_{RUN_ID}.csv")
# 同时也覆盖写“固定名”，但会先安全清理
METRICS_JSON_LATEST = os.path.join(OUT_DIR, "metrics_lora.json")
PREDS_CSV_LATEST    = os.path.join(OUT_DIR, "preds_lora.csv")

SEED = 42
BATCH_SIZE = 512
GLOBAL_EPOCHS   = 30            # 常规个体
GLOBAL_PATIENCE = 5
LR = 3e-4
WEIGHT_DECAY = 0.0
CLIP_NORM = 1.0
USE_AMP = True
CLIP_PRED = (2.0, 25.0)
SAVE_LORA_WEIGHTS = True

# —— 长尾网格（仅 P05/P21）——
GRID_PIDS = {5, 21}            # 只对这些人做网格
GRID_RANKS = [8, 12, 16, 24]
GRID_MAX_EPOCHS = 60
GRID_PATIENCE   = 10
LR_SLICE = LR * 0.5            # “稍低学习率”
SLICE_PATIENCE  = 6            # 更强早停（更严）

# —— 评测白名单（None 表示评测全部；可填 ["P05","P21"] 等）——
EVAL_PID_WHITELIST = None

# LoRA 其余固定配置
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
        self.head = nn.Linear(d_model, 1)  # bias=True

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

    def forward(self, x):
        out = self.linear(x)
        if self.lora_A is None:
            return out
        return out + self.dropout(self.lora_B(self.lora_A(x))) * self.scaling

    # 暴露 Linear 接口（保持 Linear 兼容）
    @property
    def weight(self): return self.linear.weight
    @property
    def bias(self):   return self.linear.bias
    @property
    def in_features(self):  return self.linear.in_features
    @property
    def out_features(self): return self.linear.out_features

def inject_lora_into_backbone(model: Backbone, r: int, alpha=LORA_ALPHA, dropout=LORA_DROPOUT):
    # 推断当前模型所在设备（若还未 .to(device)，那就是 cpu）
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")

    def _to_device(m):
        m.to(model_device)
        return m

    model.proj = _to_device(LoRAAdapter(model.proj, r, alpha, dropout))
    for layer in model.encoder.layers:
        layer.self_attn.out_proj = _to_device(LoRAAdapter(layer.self_attn.out_proj, r, alpha, dropout))
        layer.linear1 = _to_device(LoRAAdapter(layer.linear1, r, alpha, dropout))
        layer.linear2 = _to_device(LoRAAdapter(layer.linear2, r, alpha, dropout))
    # 头部严格冻结（仅 bias BitFit）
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
    """仅放开 head.bias 与最后一层 LayerNorm.bias。"""
    if getattr(model.head, "bias", None) is not None:
        model.head.bias.requires_grad = True
    if hasattr(model.encoder, "layers") and len(model.encoder.layers) > 0:
        last = model.encoder.layers[-1]
        if hasattr(last, "norm1") and getattr(last.norm1, "bias", None) is not None:
            last.norm1.bias.requires_grad = True
        if hasattr(last, "norm2") and getattr(last.norm2, "bias", None) is not None:
            last.norm2.bias.requires_grad = True

# ========= 评估（保持与阶段1对齐） =========
@torch.no_grad()
def infer_batches(model, dl, device):
    ys, ps, last_meal, last_bolus, last_hsin, last_hcos = [], [], [], [], [], []
    for batch in dl:
        X = batch["X"].to(device)
        y = batch["y"].cpu().numpy()
        pred = model(X).detach().cpu().numpy()  # 模型输出 mmol/L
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
    # post_meal
    m_mask = meal > MEAL_TH
    res["post_meal"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if m_mask.any():
        res["post_meal"] = {"MAE": mae(y[m_mask], p[m_mask]),
                            "RMSE": rmse(y[m_mask], p[m_mask]),
                            "R2": r2(y[m_mask], p[m_mask])}
    # post_bolus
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
    return metrics_by_slices(y, p, meal, bolus, hsin, hcos), y, p

# —— 分段加权验证指标（用于长尾早停/模型选择）——
def composite_val_score(m_val: Dict[str, Dict[str, float]]) -> float:
    ov = m_val["overall"]["MAE"]
    pm = m_val.get("post_meal", {}).get("MAE", np.nan)
    pb = m_val.get("post_bolus", {}).get("MAE", np.nan)
    nt = m_val.get("night", {}).get("MAE", np.nan)
    # 需求强调“注射后 + 夜间”，这里取 0.5*overall + 0.25*post_bolus + 0.25*night（NaN 回退 overall）
    if np.isnan(pb): pb = ov
    if np.isnan(nt): nt = ov
    return 0.5*ov + 0.25*pb + 0.25*nt

# ========= 单一配置的逐患者训练（支持“slice_focus”） =========
def train_patient_with_cfg(model_base_sd: Dict[str, torch.Tensor],
                           backbone_cfg: Dict,
                           Xtr, ytr, Xva, yva, Xte, yte,
                           pid: str, device: torch.device,
                           lora_rank: int, epochs: int, patience: int,
                           lr: float, slice_focus: bool):
    # 逐患者 z-score 目标
    mu = float(np.mean(ytr))
    sigma = float(np.std(ytr))
    if sigma <= 1e-6: sigma = 1.0
    ytr_std = (ytr - mu) / sigma

    dl_tr = DataLoader(NPZWindowDataset(Xtr, ytr_std), batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    dl_va = DataLoader(NPZWindowDataset(Xva, yva),     batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)
    dl_te = DataLoader(NPZWindowDataset(Xte, yte),     batch_size=BATCH_SIZE, shuffle=False, num_workers=0, pin_memory=True)

    # 模型 & LoRA
    model = Backbone(c_in=24, d_model=backbone_cfg["d_model"], nhead=backbone_cfg["n_head"],
                     num_layers=backbone_cfg["n_layer"], dim_ff=backbone_cfg["ffn"], dropout=backbone_cfg["dropout"])
    model.load_state_dict(model_base_sd, strict=True)
    inject_lora_into_backbone(model, r=lora_rank)
    model.to(device)  # ★ 确保新插入的 LoRA 模块也搬到 GPU
    # 冻结 + 仅 LoRA 可训 + BitFit(bias)
    for p in model.parameters(): p.requires_grad = False
    for p in lora_parameters(model): p.requires_grad = True
    enable_bitfit_biases(model)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=WEIGHT_DECAY)
    crit = nn.SmoothL1Loss(beta=1.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(USE_AMP and device.type=="cuda"))

    best_score = float("inf")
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
                pred = model(X)                 # mmol/L
                pred_std = (pred - mu) / sigma  # z-score
                loss = crit(pred_std, y)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP_NORM)
            scaler.step(opt); scaler.update()
            total_loss += loss.detach().item() * X.size(0)
            n_samples += X.size(0)
            if batch_idx == 0 and epoch == 1:
                print(f"[{pid}|r={lora_rank}] pred(mm):{float(pred.min()):.2f}~{float(pred.max()):.2f} | pred_std:{float(pred_std.min()):.2f}~{float(pred_std.max()):.2f}")
                # 设备自检（看完可注释）
                print(f"[{pid}|r={lora_rank}] device check - X:{X.device}, proj:{next(model.proj.parameters()).device}, lora_A:{model.proj.lora_A.weight.device if hasattr(model.proj, 'lora_A') else 'N/A'}")

        # 验证：长尾用“分段加权”；非长尾用 overall
        model.eval()
        with torch.no_grad():
            m_val, _, _ = evaluate(model, dl_va, device)
            score = composite_val_score(m_val) if slice_focus else m_val["overall"]["MAE"]

        if score + 1e-6 < best_score:
            best_score = score
            best_epoch = epoch
            # 只保存 LoRA 参数
            best_lora_sd = {k: v.detach().cpu() for k, v in model.state_dict().items() if ("lora_A" in k or "lora_B" in k)}
            no_improve = 0
        else:
            no_improve += 1
            # slice_focus 时更严的第二重早停（以 slice_patience 判定）
            hit_patience = (no_improve >= (SLICE_PATIENCE if slice_focus else patience))
            if hit_patience:
                # print(f"[{pid}|r={lora_rank}] early stop @ {epoch}, best @ {best_epoch}, score={best_score:.4f}")
                break

    # 载入最佳 LoRA
    if best_lora_sd is not None:
        msd = model.state_dict(); msd.update(best_lora_sd); model.load_state_dict(msd, strict=False)

    # 最终评估（mmol/L）
    m_val, yv, pv = evaluate(model, dl_va, device)
    m_tst, yt, pt = evaluate(model, dl_te, device)
    if SAVE_LORA_WEIGHTS and best_lora_sd is not None:
        torch.save(best_lora_sd, os.path.join(OUT_DIR, f"lora_{pid}_r{lora_rank}.pt"))

    return m_val, m_tst, (yv, pv), (yt, pt), {"rank": lora_rank, "epochs": best_epoch if best_epoch>0 else epochs,
                                              "patience": patience, "mu": mu, "sigma": sigma, "lr": lr,
                                              "slice_focus": slice_focus, "best_score": best_score}

# ========= 逐患者：带“长尾网格”的训练入口 =========
def train_one_patient(model_base_sd: Dict[str, torch.Tensor],
                      backbone_cfg: Dict,
                      Xtr, ytr, Xva, yva, Xte, yte,
                      pid: str, device: torch.device):

    pid_int = norm_pid_to_int(pid)
    is_grid = pid_int in GRID_PIDS

    if not is_grid:
        # 常规路径
        return train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr, Xva, yva, Xte, yte, pid, device,
            lora_rank=8, epochs=GLOBAL_EPOCHS, patience=GLOBAL_PATIENCE,
            lr=LR, slice_focus=False
        )

    # —— 长尾：网格搜索 r 与更长训练、更强分段早停 —— #
    best_pack = None
    best_sel_score = float("inf")
    for r in GRID_RANKS:
        m_val, m_tst, (yv, pv), (yt, pt), hp = train_patient_with_cfg(
            model_base_sd, backbone_cfg,
            Xtr, ytr, Xva, yva, Xte, yte, pid, device,
            lora_rank=r, epochs=GRID_MAX_EPOCHS, patience=GRID_PATIENCE,
            lr=LR_SLICE, slice_focus=True
        )
        sel_score = composite_val_score(m_val)  # 以“分段加权 MAE”选最优 r
        if sel_score < best_sel_score:
            best_sel_score = sel_score
            best_pack = (m_val, m_tst, (yv, pv), (yt, pt), hp)
        # 小提示：也可以把每个 r 的中间结果记录到 metrics["per_patient"][pid]["grid"] 中，按需开启

    return best_pack

# ========= 主流程 =========
def main():
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # —— 清理旧的固定名输出，避免误读历史坏值 —— #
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

    # 患者列表（union 后可按白名单过滤）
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
            "grid": {"pids": list(GRID_PIDS), "ranks": GRID_RANKS, "max_epochs": GRID_MAX_EPOCHS, "patience": GRID_PATIENCE,
                     "slice_patience": SLICE_PATIENCE},
            "backbone": backbone_cfg,
            "run_id": RUN_ID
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

    # 落盘（仅本次 run）
    import pandas as pd
    pd.DataFrame(rows_csv).to_csv(PREDS_CSV, index=False)
    with open(METRICS_JSON, "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved:", METRICS_JSON)
    print("Saved:", PREDS_CSV)

    # 同步一份“latest”以便你习惯的入口读取
    shutil.copyfile(METRICS_JSON, METRICS_JSON_LATEST)
    shutil.copyfile(PREDS_CSV, PREDS_CSV_LATEST)
    print("Also wrote latest symlinks:",
          METRICS_JSON_LATEST, PREDS_CSV_LATEST)

if __name__ == "__main__":
    main()
