
# %% [markdown]
# # 极简版数据预处理 PLUS（Δt、Proxy、时间节律、轻量非佩戴识别）
#
# 在原极简方案基础上增强：
# - **Δt通道**：每个模态自上次“有效观测”以来的分钟数（归一化到[0,1]，最大300min）
# - **事件代理（proxy）**：从 BG 的速度/加速度触发的 `meal_proxy` / `bolus_proxy`（指数衰减，半衰75min）
# - **时间节律**：`hour_sin/cos`、`dow_sin/cos`
# - **非佩戴识别（不切段版）**：生成 `nonwear_mask`，仅用于清洗 steps/hr/cals，避免“伪0”
#
# 特征通道顺序（共24路）：
# 1. 前6路：filled 数值（z-score） -> [bg, insulin, carbs, hr, steps, cals]
# 2. 中6路：missing 掩码（0/1，不标准化） -> 对应上面6路
# 3. 中6路：delta（since-last-observed，分钟/300，∈[0,1]，不标准化） -> 对应上面6路
# 4. 后2路：proxy 数值（z-score） -> [meal_proxy, bolus_proxy]
# 5. 后4路：time 数值（z-score） -> [hour_sin, hour_cos, dow_sin, dow_cos]
#
# 目标：y = bg[t+6]（+30min）。
# 切分：每患者内按时间70/10/20。标准化仅对（filled+proxy+time）共12个通道做全局z-score。

# %%
import os
import glob
import numpy as np
import pandas as pd
from pathlib import Path

# ============ 配置 ============
DATA_PATH = r"C:\Users\lzn\Desktop\finalProject\BrisT1D-Open Dataset\device_data\processed_state"
OUTPUT_DIR = r"C:\Users\lzn\Desktop\finalProject\data_processing\processed_minimal_plus"
OUTPUT_FILE = "brist1d_minimal_plus_2h_to_30m.npz"

GRID_MIN = 5
HIST_STEPS = 24     # 2h
FUTURE_STEPS = 6    # +30min
BG_INTERP_LIMIT = 3 # 仅短缺口（<=15min）内插
DELTA_CAP = 300     # 最大累计分钟

BASE_VARS = ["bg", "insulin", "carbs", "hr", "steps", "cals"]

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)

# 标准化通道索引：对下述索引做z-score（其余通道保持原尺度）
# 0..5: filled, 18..23: proxy+time
ZSCORE_IDX = list(range(0,6)) + list(range(18,24))

# %%
def debug_collect_patient_files():
    cwd = Path.cwd()
    data_dir = Path(DATA_PATH)
    abs_dir = (cwd / data_dir).resolve() if not data_dir.is_absolute() else data_dir

    print(f"[DEBUG] CWD: {cwd}")
    print(f"[DEBUG] DATA_PATH(raw): {DATA_PATH}")
    print(f"[DEBUG] DATA_PATH(resolved): {abs_dir}")
    print(f"[DEBUG] Exists: {abs_dir.exists()} | IsDir: {abs_dir.is_dir()}")

    try:
        sample = list(abs_dir.iterdir())[:10]
        print("[DEBUG] Entries in DATA_PATH (top 10):", [p.name for p in sample])
    except Exception as e:
        print(f"[DEBUG] listdir error: {e}")

    pats = sorted(glob.glob(str(abs_dir / "P*.csv")))
    if not pats:
        pats = sorted(glob.glob(str(abs_dir / "**" / "P*.csv"), recursive=True))
    if not pats:
        pats = sorted(glob.glob(str(abs_dir / "p*.csv")))
    if not pats:
        pats = sorted(glob.glob(str(abs_dir / "**" / "p*.csv"), recursive=True))

    if not pats:
        raise FileNotFoundError(
            f"未找到患者CSV。请检查目录是否存在：{abs_dir}，以及文件命名是否形如 Pxx.csv。"
        )
    print(f"[INFO] 找到 {len(pats)} 个患者文件")
    return pats

# %%
def load_patient_csv(path):
    df = pd.read_csv(path)
    needed = ["timestamp"] + BASE_VARS
    for col in needed:
        if col not in df.columns:
            df[col] = np.nan

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp")
    df = df.drop_duplicates(subset=["timestamp"], keep="last")

    if len(df) == 0:
        return df

    full_index = pd.date_range(df["timestamp"].iloc[0], df["timestamp"].iloc[-1], freq=f"{GRID_MIN}min", tz="UTC")
    df = df.set_index("timestamp").reindex(full_index)
    df.index.name = "timestamp"
    df = df[BASE_VARS]
    return df.reset_index()

# %%
def tiny_gap_interpolate(series, limit=3):
    return series.astype(float).interpolate(method="linear", limit=limit, limit_direction="both")

def compute_delta_minutes(missing_01, freq_min=5, cap=300):
    delta = np.zeros(len(missing_01), dtype=np.int16)
    last_obs = -1
    for i, miss in enumerate(missing_01.astype(bool)):
        if not miss:  # 有观测
            delta[i] = 0
            last_obs = i
        else:
            if last_obs < 0:
                delta[i] = cap
            else:
                delta[i] = min(cap, (i - last_obs) * freq_min)
    return delta

def decay_forward(trig, half_life_bins=15):
    # 每5min为1bin，半衰75min->15bin
    lam = np.exp(-np.log(2) / half_life_bins)
    y = np.zeros_like(trig, dtype=float)
    active = 0.0
    for i, t in enumerate(trig.astype(int)):
        active = max(t, active * lam)
        y[i] = active
    return y

# %%
def minimal_plus_missing_and_features(df):
    """极简+增强缺失处理与特征：bg短插值；hr/cals小缺口内插；轻量非佩戴识别；
       生成 *_missing、*_delta、proxy、time；并给出 *_filled。
    """
    out = df.copy()

    # 原始缺失掩码
    for v in BASE_VARS:
        out[f"{v}_orig_missing"] = out[v].isna().astype(np.int8)

    # === 先构建 filled（按原生定义） ===
    # bg：短缺口内插（长缺口仍 NaN）
    out["bg_filled"] = tiny_gap_interpolate(out["bg"], limit=BG_INTERP_LIMIT)

    # hr/cals：小缺口内插，其它 NaN 保留
    out["hr_filled"]   = tiny_gap_interpolate(out["hr"], limit=BG_INTERP_LIMIT)
    out["cals_filled"] = tiny_gap_interpolate(out["cals"], limit=BG_INTERP_LIMIT)

    # steps/insulin/carbs：不插值，NaN->0（先不填，留到清洗后一起填）
    out["steps_filled"]   = out["steps"].astype(float)
    out["insulin_filled"] = out["insulin"].astype(float)
    out["carbs_filled"]   = out["carbs"].astype(float)

    # steps 负值裁0
    out["steps_filled"] = np.maximum(out["steps_filled"], 0)

    # === 轻量非佩戴识别（基于 90min 窗 & 50%有效点），不切段，仅生成 nonwear_mask 并清洗 ===
    out = detect_nonwear_quick(out, win_bins=18, pad_bins=6)

    # === 清洗后的最终 filled：将残余 NaN -> 0，并生成 missing 掩码 ===
    for v in ["bg", "insulin", "carbs", "hr", "steps", "cals"]:
        # missing：基于最终可用的 filled 是否 NaN（hr/cals在非佩戴期被置NaN；bg长缺口仍NaN）
        if v == "bg":
            miss = out["bg_filled"].isna()
            out["bg_missing"] = miss.astype(np.int8)
            out["bg_filled"]  = out["bg_filled"].fillna(0.0)
        else:
            miss = out[f"{v}_filled"].isna()
            out[f"{v}_missing"] = miss.astype(np.int8)
            out[f"{v}_filled"]  = out[f"{v}_filled"].fillna(0.0)

    # === Δt（since-last-observed，基于“有效观测”的定义） ===
    # 定义“有效观测”：bg/insulin/carbs 使用“原始非NaN”；
    # hr/steps/cals 使用“原始非NaN 且 nonwear_mask==0”
    nonwear = out.get("nonwear_mask", pd.Series([0]*len(out))).to_numpy().astype(bool)

    bg_miss_eff      = out["bg"].isna().to_numpy()
    insulin_miss_eff = out["insulin"].isna().to_numpy()
    carbs_miss_eff   = out["carbs"].isna().to_numpy()
    hr_miss_eff      = np.logical_or(out["hr"].isna().to_numpy(), nonwear)
    steps_miss_eff   = np.logical_or(out["steps"].isna().to_numpy(), nonwear)
    cals_miss_eff    = np.logical_or(out["cals"].isna().to_numpy(), nonwear)

    out["bg_delta"]      = compute_delta_minutes(bg_miss_eff,      freq_min=GRID_MIN, cap=DELTA_CAP) / DELTA_CAP
    out["insulin_delta"] = compute_delta_minutes(insulin_miss_eff, freq_min=GRID_MIN, cap=DELTA_CAP) / DELTA_CAP
    out["carbs_delta"]   = compute_delta_minutes(carbs_miss_eff,   freq_min=GRID_MIN, cap=DELTA_CAP) / DELTA_CAP
    out["hr_delta"]      = compute_delta_minutes(hr_miss_eff,      freq_min=GRID_MIN, cap=DELTA_CAP) / DELTA_CAP
    out["steps_delta"]   = compute_delta_minutes(steps_miss_eff,   freq_min=GRID_MIN, cap=DELTA_CAP) / DELTA_CAP
    out["cals_delta"]    = compute_delta_minutes(cals_miss_eff,    freq_min=GRID_MIN, cap=DELTA_CAP) / DELTA_CAP

    # === 事件代理：从BG的一阶/二阶变化触发 ===
    bgf = out["bg_filled"].to_numpy()
    vel = np.r_[0.0, np.diff(bgf)]  # 单位：mmol/L per 5min
    acc = np.r_[0.0, np.diff(vel)]

    def smooth(x, win=5):
        return pd.Series(x).rolling(win, min_periods=1, center=True).mean().to_numpy()

    vel_s = smooth(vel, win=5)
    acc_s = smooth(acc, win=5)

    meal_trig  = (vel_s >= 0.08) & (acc_s >= 0.04) & ((out["steps_filled"] > 0) | (out["cals_filled"] > 1))
    bolus_trig = (vel_s <= -0.08) & (acc_s <= -0.04)

    out["meal_proxy"]  = decay_forward(meal_trig, half_life_bins=15)
    out["bolus_proxy"] = decay_forward(bolus_trig, half_life_bins=15)

    # === 时间节律 ===
    ts = pd.to_datetime(out["timestamp"], utc=True)
    hour = ts.dt.tz_convert("UTC").dt.hour + ts.dt.minute / 60.0
    out["hour_sin"] = np.sin(2*np.pi*hour/24)
    out["hour_cos"] = np.cos(2*np.pi*hour/24)
    dow = ts.dt.weekday + hour/24.0
    out["dow_sin"]  = np.sin(2*np.pi*dow/7)
    out["dow_cos"]  = np.cos(2*np.pi*dow/7)

    return out

# %%
def detect_nonwear_quick(out, win_bins=18, pad_bins=6):
    """轻量非佩戴识别（不切段）：返回添加 nonwear_mask 的 DataFrame，并清洗 steps/hr/cals -> NaN。"""
    N = len(out)
    steps = out["steps_filled"].to_numpy().astype(float)
    cals  = out["cals_filled"].to_numpy().astype(float)
    hr    = out["hr_filled"].to_numpy().astype(float)

    # 有效点判断：至少 steps/cals/hr 之一非NaN
    valid = ~(np.isnan(steps) & np.isnan(cals) & np.isnan(hr))

    # 准备滚动量
    steps_pos = np.nan_to_num((steps > 0).astype(int), nan=0)
    cals_v = np.nan_to_num(cals, nan=0.0)
    cals_cnt = (~np.isnan(cals)).astype(int)
    hr_nan = np.isnan(hr).astype(int)

    # hr rolling std(3)
    hr_series = pd.Series(hr)
    hr_std3 = hr_series.rolling(3, min_periods=1, center=True).std().to_numpy()
    hr_std3_v = np.nan_to_num(hr_std3, nan=0.0)
    std_cnt = (~np.isnan(hr_std3)).astype(int)

    # cumulative sums for O(1) window stats
    def csum(x): return np.r_[0, np.cumsum(x)]
    cs_steps = csum(steps_pos)
    cs_cals_v = csum(cals_v)
    cs_cals_cnt = csum(cals_cnt)
    cs_valid = csum(valid.astype(int))
    cs_hr_nan = csum(hr_nan)
    cs_std_v = csum(hr_std3_v)
    cs_std_cnt = csum(std_cnt)

    cand = np.zeros(N, dtype=bool)
    for i in range(N - win_bins + 1):
        j = i + win_bins
        win_len = win_bins

        # 有效性阈值 ≥50%
        eff = (cs_valid[j] - cs_valid[i]) / win_len
        if eff < 0.5:
            continue

        # 条件1：sum(steps>0) ≤ 2
        cond1 = (cs_steps[j] - cs_steps[i]) <= 2

        # 条件2：mean(cals) ≤ 1（忽略NaN）
        cnt = (cs_cals_cnt[j] - cs_cals_cnt[i])
        mean_cals = ((cs_cals_v[j] - cs_cals_v[i]) / max(cnt, 1))
        cond2 = mean_cals <= 1.0

        # 条件3：hr全NaN 或 rolling_std(hr,3) 的窗口均值 ≤ 1 bpm
        hrnan_cnt = (cs_hr_nan[j] - cs_hr_nan[i])
        if hrnan_cnt == win_len:
            cond3 = True
        else:
            std_sum = (cs_std_v[j] - cs_std_v[i])
            std_count = max((cs_std_cnt[j] - cs_std_cnt[i]), 1)
            cond3 = (std_sum / std_count) <= 1.0

        if cond1 and cond2 and cond3:
            cand[i:j] = True

    # 膨胀（前后各 pad_bins）：用卷积近似
    if pad_bins > 0:
        kernel = np.ones(2*pad_bins + 1, dtype=int)
        padded = np.convolve(cand.astype(int), kernel, mode="same") > 0
        mask = padded
    else:
        mask = cand

    out["nonwear_mask"] = mask.astype(np.int8)

    # 清洗：非佩戴期 steps/hr/cals → NaN（后续将 NaN->0 + missing=1）
    for v in ["steps", "hr", "cals"]:
        col = f"{v}_filled"
        out.loc[mask, col] = np.nan
        out.loc[mask, f"{v}_missing"] = 1  # 强制标记为缺失

    return out

# %%
def make_windows_for_patient(df, patient_id):
    """构造窗口：24步历史，目标为 bg[t+6]，若历史 bg_filled 含NaN或目标NaN则丢弃。"""
    df = df.sort_values("timestamp").reset_index(drop=True)

    filled_cols  = ["bg_filled","insulin_filled","carbs_filled","hr_filled","steps_filled","cals_filled"]
    missing_cols = ["bg_missing","insulin_missing","carbs_missing","hr_missing","steps_missing","cals_missing"]
    delta_cols   = ["bg_delta","insulin_delta","carbs_delta","hr_delta","steps_delta","cals_delta"]
    proxy_cols   = ["meal_proxy","bolus_proxy"]
    time_cols    = ["hour_sin","hour_cos","dow_sin","dow_cos"]

    feat_cols = filled_cols + missing_cols + delta_cols + proxy_cols + time_cols  # 24通道

    # 防御：确保列存在
    for c in feat_cols:
        if c not in df.columns:
            df[c] = 0.0

    records = []
    n = len(df)
    for i in range(n):
        t_hist_start = i - (HIST_STEPS - 1)
        t_hist_end   = i
        t_future     = i + FUTURE_STEPS
        if t_hist_start < 0 or t_future >= n:
            continue

        hist = df.iloc[t_hist_start:t_hist_end+1]
        if hist["bg_filled"].isna().any():
            continue

        y = df.iloc[t_future]["bg"]
        if pd.isna(y):
            continue

        X_hist = hist[feat_cols].to_numpy(dtype=np.float32)  # (24, 24)
        y_val  = np.float32(y)

        records.append({
            "X": X_hist,
            "y": y_val,
            "pid": patient_id,
            "time": df.iloc[t_hist_end]["timestamp"]
        })
    return records

# %%
def time_split_indices(times, ratios=(0.7, 0.1, 0.2)):
    idx_sorted = np.argsort(times)
    n = len(idx_sorted)
    n_train = int(n * ratios[0])
    n_val   = int(n * ratios[1])
    train_idx = idx_sorted[:n_train]
    val_idx   = idx_sorted[n_train:n_train+n_val]
    test_idx  = idx_sorted[n_train+n_val:]
    return train_idx, val_idx, test_idx

# %%
def fit_scaler_on_channels(X, channels):
    """在指定通道上拟合全局 mean/std（跨 batch 与时间），返回 (mean, std)。"""
    if X.size == 0:
        return np.zeros(len(channels), dtype=np.float32), np.ones(len(channels), dtype=np.float32)
    sel = X[:, :, channels].reshape(-1, len(channels))
    mean = sel.mean(axis=0)
    std  = sel.std(axis=0)
    std  = np.where(std < 1e-8, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)

def apply_scaler_on_channels(X, channels, mean, std):
    X = X.copy()
    # 广播到 (N, T, C_sel)
    X[:, :, channels] = (X[:, :, channels] - mean.reshape(1,1,-1)) / std.reshape(1,1,-1)
    return X

# %%
def export_npz(path, **arrays):
    np.savez_compressed(path, **arrays)
    print(f"[INFO] 已保存：{path} | 大小 {Path(path).stat().st_size/1024:.1f} KB")

# %%
def main():
    print("开始执行【极简PLUS】数据预处理...")
    patient_files = debug_collect_patient_files()

    all_train, all_val, all_test = [], [], []
    all_train_y, all_val_y, all_test_y = [], [], []
    all_train_pid, all_val_pid, all_test_pid = [], [], []
    all_train_t, all_val_t, all_test_t = [], [], []

    total_windows = 0

    for p in patient_files:
        patient_id = Path(p).stem
        print(f"\n[INFO] 处理 {patient_id} ...")
        df = load_patient_csv(p)
        if df.empty:
            print(f"[WARN] {patient_id} 数据为空，跳过")
            continue

        df = minimal_plus_missing_and_features(df)

        recs = make_windows_for_patient(df, patient_id)
        if not recs:
            print(f"[WARN] {patient_id} 无可用窗口，跳过")
            continue

        times = np.array([r["time"].value for r in recs])
        tr_idx, va_idx, te_idx = time_split_indices(times, (0.7, 0.1, 0.2))

        def take(idx):
            X = np.stack([recs[i]["X"] for i in idx], axis=0).astype(np.float32)
            y = np.stack([recs[i]["y"] for i in idx], axis=0).astype(np.float32)
            pid = np.array([recs[i]["pid"] for i in idx])
            t   = np.array([pd.Timestamp(recs[i]["time"]).isoformat() for i in idx])
            return X, y, pid, t

        Xtr, ytr, pidtr, ttr = take(tr_idx)
        Xva, yva, pidva, tva = take(va_idx)
        Xte, yte, pidte, tte = take(te_idx)

        all_train.append(Xtr); all_train_y.append(ytr); all_train_pid.append(pidtr); all_train_t.append(ttr)
        all_val.append(Xva);   all_val_y.append(yva);   all_val_pid.append(pidva);   all_val_t.append(tva)
        all_test.append(Xte);  all_test_y.append(yte);  all_test_pid.append(pidte);  all_test_t.append(tte)

        total_windows += len(recs)
        print(f"[INFO] {patient_id} 窗口: total={len(recs)}, train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

    if total_windows == 0:
        raise RuntimeError("未生成任何窗口，请检查数据路径或列名是否匹配。")

    # 聚合
    X_train = np.concatenate(all_train, axis=0)
    y_train = np.concatenate(all_train_y, axis=0)
    pid_train = np.concatenate(all_train_pid, axis=0)
    time_train = np.concatenate(all_train_t, axis=0)

    X_val = np.concatenate(all_val, axis=0) if all_val else np.empty((0, HIST_STEPS, 24), dtype=np.float32)
    y_val = np.concatenate(all_val_y, axis=0) if all_val else np.empty((0,), dtype=np.float32)
    pid_val = np.concatenate(all_val_pid, axis=0) if all_val else np.empty((0,), dtype=object)
    time_val = np.concatenate(all_val_t, axis=0) if all_val else np.empty((0,), dtype=object)

    X_test = np.concatenate(all_test, axis=0) if all_test else np.empty((0, HIST_STEPS, 24), dtype=np.float32)
    y_test = np.concatenate(all_test_y, axis=0) if all_test else np.empty((0,), dtype=np.float32)
    pid_test = np.concatenate(all_test_pid, axis=0) if all_test else np.empty((0,), dtype=object)
    time_test = np.concatenate(all_test_t, axis=0) if all_test else np.empty((0,), dtype=object)

    print("\n[INFO] 聚合完成：")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Val  : X={X_val.shape}, y={y_val.shape}")
    print(f"  Test : X={X_test.shape}, y={y_test.shape}")

    # === 标准化：仅对 ZSCORE_IDX 通道做全局 z-score（使用训练集统计量） ===
    mean, std = fit_scaler_on_channels(X_train, ZSCORE_IDX)
    X_train = apply_scaler_on_channels(X_train, ZSCORE_IDX, mean, std).astype(np.float32)
    X_val   = apply_scaler_on_channels(X_val,   ZSCORE_IDX, mean, std).astype(np.float32) if X_val.size else X_val
    X_test  = apply_scaler_on_channels(X_test,  ZSCORE_IDX, mean, std).astype(np.float32) if X_test.size else X_test

    # 断言无 NaN
    for name, X, y in [("Train", X_train, y_train), ("Val", X_val, y_val), ("Test", X_test, y_test)]:
        if X.size:
            assert not np.isnan(X).any(), f"{name} X 含 NaN"
        if y.size:
            assert not np.isnan(y).any(), f"{name} y 含 NaN"

    # 导出
    meta_text = ("channels: [filled: bg,insulin,carbs,hr,steps,cals] + "
                 "[missing: bg,insulin,carbs,hr,steps,cals] + "
                 "[delta: bg,insulin,carbs,hr,steps,cals] + "
                 "[proxy: meal,bolus] + [time: hour_sin,hour_cos,dow_sin,dow_cos]")

    out_path = str(Path(OUTPUT_DIR) / OUTPUT_FILE)
    export_npz(
        out_path,
        X_train=X_train, y_train=y_train, pid_train=pid_train, time_train=time_train,
        X_val=X_val,     y_val=y_val,     pid_val=pid_val,     time_val=time_val,
        X_test=X_test,   y_test=y_test,   pid_test=pid_test,   time_test=time_test,
        zscore_idx=np.array(ZSCORE_IDX, dtype=np.int32),
        mean=mean, std=std,
        meta=np.array([meta_text], dtype=object)
    )

    print("\n[DONE] 预处理完成！\n"
          "特征通道顺序：前6 filled、随后6 missing、随后6 delta、随后2 proxy、最后4 time，共24通道。\n"
          "仅对 filled+proxy+time 做 z-score；delta∈[0,1]，missing∈{0,1}。")

# %%
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("[FATAL] 运行失败：", e)
        raise
