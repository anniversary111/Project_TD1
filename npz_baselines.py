#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BrisT1D — NPZ Data Validation and Strong Baselines (Persistence + GBDT)
After running, will export statistical tables, channel mappings, and evaluation files for two types of baselines in OUT_DIR.
"""

import os, json, math, numpy as np, pandas as pd
from typing import Dict

# ===== Paths and Parameters =====
# Modify as needed: change the path to your actual .npz location
NPZ_PATH = "./data_processing/processed_minimal_plus/brist1d_minimal_plus_2h_to_30m.npz"
OUT_DIR = "./npz_baselines"
os.makedirs(OUT_DIR, exist_ok=True)

CHANNELS = [
    "bg_filled","insulin_filled","carbs_filled","hr_filled","steps_filled","cals_filled",
    "bg_missing","insulin_missing","carbs_missing","hr_missing","steps_missing","cals_missing",
    "bg_deltat","insulin_deltat","carbs_deltat","hr_deltat","steps_deltat","cals_deltat",
    "meal_proxy","bolus_proxy",
    "hour_sin","hour_cos","dow_sin","dow_cos"
]

MEAL_TH  = 0.3
BOLUS_TH = 0.3
NIGHT_HOURS = (0, 6)

# Training acceleration: True means GBDT only trains and validates on sampled subsets; False for full data
FAST_MODE   = True
FAST_TRAIN_N= 30000
FAST_VAL_N  =  8000
FAST_TEST_N = 12000
np.random.seed(42)

def load_npz(npz_path: str) -> Dict[str, np.ndarray]:
    data = np.load(npz_path, allow_pickle=True)
    print("NPZ keys:", list(data.keys()))
    return {k: data[k] for k in data.keys()}

def basic_info(arr: np.ndarray, name: str):
    print(f"{name} shape:", arr.shape)

def pstats(x: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(x)), "std": float(np.std(x)), "min": float(np.min(x)),
        "p1": float(np.percentile(x,1)), "p50": float(np.percentile(x,50)),
        "p99": float(np.percentile(x,99)), "max": float(np.max(x))
    }

def atan2_to_hour(sin_val: np.ndarray, cos_val: np.ndarray) -> np.ndarray:
    angle = np.arctan2(sin_val, cos_val)
    angle = np.where(angle < 0, angle + 2*np.pi, angle)
    return angle/(2*np.pi)*24.0

def rmse(y_true, y_pred): return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
def mae(y_true, y_pred):  return float(np.mean(np.abs(y_true - y_pred)))
def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

# ========== 1) Read NPZ and Shape Validation ==========
npz = load_npz(NPZ_PATH)

required = ["X_train","y_train","X_val","y_val","X_test","y_test"]
miss = [k for k in required if k not in npz]
if miss: raise RuntimeError(f"NPZ missing required keys: {miss}")

X_train, y_train = npz["X_train"], npz["y_train"]
X_val,   y_val   = npz["X_val"],   npz["y_val"]
X_test,  y_test  = npz["X_test"],  npz["y_test"]

basic_info(X_train,"X_train"); basic_info(y_train,"y_train")
basic_info(X_val,"X_val");     basic_info(y_val,"y_val")
basic_info(X_test,"X_test");   basic_info(y_test,"y_test")

if X_train.shape[2] != 24: raise ValueError(f"Number of channels should be 24, current: {X_train.shape[2]}")

pid_train = npz.get("pid_train", None)
pid_val   = npz.get("pid_val", None)
pid_test  = npz.get("pid_test", None)

t_train = npz.get("t_train",  npz.get("time_train", None))
t_val   = npz.get("t_val",    npz.get("time_val", None))
t_test  = npz.get("t_test",   npz.get("time_test", None))

# ========== 2) Statistical Tables ==========
def compute_overall_stats(split_name: str, X: np.ndarray, y: np.ndarray) -> Dict[str,float]:
    d = {"split": split_name, "N": int(X.shape[0])}
    d.update({f"y_{k}": v for k,v in pstats(y).items()})
    return d

overall = pd.DataFrame([
    compute_overall_stats("train", X_train, y_train),
    compute_overall_stats("val",   X_val,   y_val),
    compute_overall_stats("test",  X_test,  y_test)
])
overall.to_csv(os.path.join(OUT_DIR,"dataset_stats_overall.csv"), index=False)
print("Written:", os.path.join(OUT_DIR,"dataset_stats_overall.csv"))

def compute_channel_stats(X: np.ndarray, split_name: str) -> pd.DataFrame:
    n,T,C = X.shape
    rows = []
    for c in range(C):
        name = CHANNELS[c] if c < len(CHANNELS) else f"ch{c}"
        if 6 <= c <= 17:
            agg = X[:,:,c].mean(axis=1)    # missing/deltat use full window mean
        else:
            agg = X[:,-1,c]                # other channels use last step
        s = pstats(agg); s.update({"split": split_name, "channel": name})
        rows.append(s)
    return pd.DataFrame(rows)

df_ch_train = compute_channel_stats(X_train, "train")
df_ch_train.to_csv(os.path.join(OUT_DIR,"channel_stats_train.csv"), index=False)
print("Written:", os.path.join(OUT_DIR,"channel_stats_train.csv"))

def compute_per_patient_stats(y: np.ndarray, pid: np.ndarray, split_name:str) -> pd.DataFrame:
    if pid is None: return pd.DataFrame()
    rows=[]
    for p in np.unique(pid):
        m = (pid == p); s = pstats(y[m])
        s.update({"split":split_name, "pid": str(p), "N": int(m.sum())})
        rows.append(s)
    return pd.DataFrame(rows)

df_pp = pd.concat([
    compute_per_patient_stats(y_train, pid_train, "train"),
    compute_per_patient_stats(y_val,   pid_val,   "val"),
    compute_per_patient_stats(y_test,  pid_test,  "test"),
], axis=0, ignore_index=True) if pid_train is not None else pd.DataFrame()

if not df_pp.empty:
    df_pp.to_csv(os.path.join(OUT_DIR,"dataset_stats_per_patient.csv"), index=False)
    print("Written:", os.path.join(OUT_DIR,"dataset_stats_per_patient.csv"))

# ========== 3) Channel Mapping ==========
with open(os.path.join(OUT_DIR,"channels.json"),"w",encoding="utf-8") as f:
    json.dump({
        "channels": CHANNELS,
        "notes": {
            "zscore_channels": list(range(0,6))+list(range(18,24)),
            "missing_channels": list(range(6,12)),
            "deltat_channels":  list(range(12,18)),
            "target": "bg[t+6] (+30min)",
            "window_T": 24
        }
    }, f, ensure_ascii=False, indent=2)
print("Written:", os.path.join(OUT_DIR,"channels.json"))

# ========== 4) (Optional) PyTorch DataLoader Template ==========
try:
    import torch
    from torch.utils.data import Dataset, DataLoader
    class NPZWindowDataset(Dataset):
        def __init__(self, X, y, pid=None, t=None):
            self.X = X.astype(np.float32); self.y = y.astype(np.float32)
            self.pid = pid; self.t = t
        def __len__(self): return len(self.X)
        def __getitem__(self, i):
            item={"X": self.X[i], "y": self.y[i]}
            if self.pid is not None: item["pid"]=self.pid[i]
            if self.t   is not None: item["t"]=self.t[i]
            return item
    # Example (not actually iterating)
    ds_train = NPZWindowDataset(X_train, y_train, pid_train, t_train)
    dl_train = DataLoader(ds_train, batch_size=512, shuffle=True, num_workers=0)
    print("DataLoader template ready.")
except Exception as e:
    print("PyTorch not available, skipping DataLoader template.", e)

# ========== 5) Persistence (Zero-Order Hold) Baseline (Fixed: Inverse Standardization) ==========

# 1) Parse z-score information to get bg channel (index 0) mean/std
def _resolve_bg_stats(npz_obj):
    zs_idx = npz_obj.get("zscore_idx", None)
    mu_all = npz_obj.get("mean", None)
    sd_all = npz_obj.get("std", None)
    if zs_idx is None or mu_all is None or sd_all is None:
        print("[persistence] zscore_idx/mean/std not found, defaulting to bg not z-scored; no inverse standardization.")
        return None, None
    zs_idx = np.asarray(zs_idx).ravel()
    mu_all = np.asarray(mu_all).ravel()
    sd_all = np.asarray(sd_all).ravel()
    # zscore_idx stores the "channel index list" that has been z-scored, we find 0 (bg_filled) in it
    match = np.where(zs_idx == 0)[0]
    if match.size == 0:
        print("[persistence] No 0 (bg channel) in zscore_idx, no inverse standardization.")
        return None, None
    pos = int(match[0])
    bg_mean = float(mu_all[pos])
    bg_std  = float(sd_all[pos]) if float(sd_all[pos]) != 0.0 else 1.0
    print(f"[persistence] Will perform inverse standardization on persistence baseline: bg_mean={bg_mean:.6f}, bg_std={bg_std:.6f}")
    return bg_mean, bg_std

_BG_MEAN, _BG_STD = _resolve_bg_stats(npz)

# 2) Use inverse standardized last step bg as prediction
def predict_persistence(X: np.ndarray) -> np.ndarray:
    """
    Prediction = last step bg_filled (channel 0) value in mmol/L scale.
    If NPZ provides zscore parameters, perform inverse standardization: y = z * std + mean
    """
    bg_last_z = X[:, -1, 0]  # last step bg (z-scored value)
    if _BG_MEAN is not None and _BG_STD is not None:
        return bg_last_z * _BG_STD + _BG_MEAN
    # Fallback: if can't inverse standardize, return directly (not recommended, but can run)
    return bg_last_z

# 3) Evaluate + Write per-sample predictions
def evaluate_split(name: str, X: np.ndarray, y: np.ndarray, out_dir: str):
    y_pred = predict_persistence(X)
    res = {}
    res["overall"] = {"MAE": mae(y, y_pred), "RMSE": rmse(y, y_pred), "R2": r2(y, y_pred)}

    # Post-meal: threshold in z-score scale (proxy already z-scored)
    meal_mask = X[:, -1, 18] > MEAL_TH
    res["post_meal"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if meal_mask.any():
        res["post_meal"] = {
            "MAE": mae(y[meal_mask], y_pred[meal_mask]),
            "RMSE": rmse(y[meal_mask], y_pred[meal_mask]),
            "R2": r2(y[meal_mask], y_pred[meal_mask]),
        }

    # Insulin: same principle
    bolus_mask = X[:, -1, 19] > BOLUS_TH
    res["post_bolus"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if bolus_mask.any():
        res["post_bolus"] = {
            "MAE": mae(y[bolus_mask], y_pred[bolus_mask]),
            "RMSE": rmse(y[bolus_mask], y_pred[bolus_mask]),
            "R2": r2(y[bolus_mask], y_pred[bolus_mask]),
        }

    # Night: solve hour from hour_sin/cos
    hours = atan2_to_hour(X[:, -1, 20], X[:, -1, 21])
    night_mask = (hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])
    res["night"] = {"MAE": float("nan"), "RMSE": float("nan"), "R2": float("nan")}
    if night_mask.any():
        res["night"] = {
            "MAE": mae(y[night_mask], y_pred[night_mask]),
            "RMSE": rmse(y[night_mask], y_pred[night_mask]),
            "R2": r2(y[night_mask], y_pred[night_mask]),
        }

    # Write per-sample predictions (mmol/L scale)
    out_csv = os.path.join(out_dir, f"baseline_persistence_{name}.csv")
    pd.DataFrame({"y_true": y, "y_pred": y_pred}).to_csv(out_csv, index=False)
    return res

# 4) Metrics output for three splits
metrics_persistence = {
    "train": evaluate_split("train", X_train, y_train, OUT_DIR),
    "val":   evaluate_split("val",   X_val,   y_val,   OUT_DIR),
    "test":  evaluate_split("test",  X_test,  y_test,  OUT_DIR),
}
with open(os.path.join(OUT_DIR, "metrics_persistence.json"), "w") as f:
    json.dump(metrics_persistence, f, indent=2)
print("Persistence baseline completed (evaluated in mmol/L scale).")

# ========== 6) GBDT Strong Baseline (XGBoost preferred, fallback to sklearn HGBR) ==========
def extract_features(X: np.ndarray) -> pd.DataFrame:
    n,T,C = X.shape
    BG   = X[:,:,0]; INS = X[:,:,1]; CARB = X[:,:,2]
    MISS = X[:,:,6:12]; DELT = X[:,:,12:18]
    MEAL = X[:,:,18];   BOLUS= X[:,:,19]
    Hsin = X[:,:,20];   Hcos = X[:,:,21]
    Dsin = X[:,:,22];   Dcos = X[:,:,23]

    feats = {}
    # BG lags
    for L in [1,2,3,4,5,6,12,24]:
        feats[f"bg_lag_{L}"] = BG[:, -L]
    # window stats
    def wstats(arr, w, pfx):
        sub = arr[:, -w:]
        feats[f"{pfx}_mean"]  = sub.mean(axis=1)
        feats[f"{pfx}_std"]   = sub.std(axis=1)
        feats[f"{pfx}_range"] = sub.max(axis=1) - sub.min(axis=1)
        feats[f"{pfx}_p10"]   = np.percentile(sub,10,axis=1)
        feats[f"{pfx}_p50"]   = np.percentile(sub,50,axis=1)
        feats[f"{pfx}_p90"]   = np.percentile(sub,90,axis=1)
        x = np.arange(w, dtype=np.float32); x = (x - x.mean())/(x.std()+1e-6)
        slope = np.sum((sub - sub.mean(axis=1, keepdims=True))*x, axis=1)/(np.sum(x**2)+1e-6)
        feats[f"{pfx}_slope"] = slope
    wstats(BG, 12, "bg_w12"); wstats(BG, 24, "bg_w24")
    # events & rhythms
    feats["meal_proxy_last"]  = MEAL[:, -1]
    feats["bolus_proxy_last"] = BOLUS[:, -1]
    feats["hour_sin_last"]    = Hsin[:, -1]
    feats["hour_cos_last"]    = Hcos[:, -1]
    feats["dow_sin_last"]     = Dsin[:, -1]
    feats["dow_cos_last"]     = Dcos[:, -1]
    # insulin / carbs sums
    for w in [6,12,24]:
        feats[f"ins_sum_w{w}"]  = INS[:, -w:].sum(axis=1)
        feats[f"carb_sum_w{w}"] = CARB[:, -w:].sum(axis=1)
    # missing / deltat
    feats["missing_mean"]      = MISS.mean(axis=(1,2))
    feats["deltat_mean"]       = DELT.mean(axis=(1,2))
    feats["missing_last_mean"] = MISS[:, -1, :].mean(axis=1)
    feats["deltat_last_mean"]  = DELT[:, -1, :].mean(axis=1)
    return pd.DataFrame(feats)

def sample_pair(X,y,n):
    if (not FAST_MODE) or (n>=len(X)): return X,y
    idx = np.random.choice(len(X), size=n, replace=False)
    return X[idx], y[idx]

Xtr_b, ytr_b = sample_pair(X_train, y_train, FAST_TRAIN_N)
Xva_b, yva_b = sample_pair(X_val,   y_val,   FAST_VAL_N)
Xte_b, yte_b = sample_pair(X_test,  y_test,  FAST_TEST_N)

Xtr_df, Xva_df, Xte_df = extract_features(Xtr_b), extract_features(Xva_b), extract_features(Xte_b)

impl = None
def train_and_get_predictor():
    global impl
    try:
        import xgboost as xgb
        dtr = xgb.DMatrix(Xtr_df, label=ytr_b)
        dva = xgb.DMatrix(Xva_df, label=yva_b)
        params = {
            "max_depth": 6, "eta": 0.05, "subsample": 0.9, "colsample_bytree": 0.9,
            "objective": "reg:squarederror", "eval_metric": "mae", "tree_method": "hist"
        }
        bst = xgb.train(params, dtr, num_boost_round=600, evals=[(dtr,"train"),(dva,"val")],
                        early_stopping_rounds=50, verbose_eval=False)
        impl = "xgboost"
        def predict_fn(Xdf): return bst.predict(xgb.DMatrix(Xdf), iteration_range=(0, bst.best_iteration+1))
        return predict_fn
    except Exception as e:
        print("XGBoost not available, falling back to sklearn HistGradientBoosting. Reason:", e)
        from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
        from sklearn.ensemble import HistGradientBoostingRegressor
        model = HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_iter=150)
        model.fit(Xtr_df.values, ytr_b)
        impl = "sklearn_hgbr"
        def predict_fn(Xdf): return model.predict(Xdf.values)
        return predict_fn

predict_fn = train_and_get_predictor()

def eval_gbdt(name, Xdf, Xraw, y):
    y_pred = predict_fn(Xdf)
    res = {"overall": {"MAE": mae(y,y_pred), "RMSE": rmse(y,y_pred), "R2": r2(y,y_pred)}}
    meal_mask = Xraw[:, -1, 18] > MEAL_TH
    res["post_meal"] = {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
    if meal_mask.any():
        res["post_meal"] = {"MAE": mae(y[meal_mask], y_pred[meal_mask]),
                            "RMSE": rmse(y[meal_mask], y_pred[meal_mask]),
                            "R2": r2(y[meal_mask], y_pred[meal_mask])}
    bolus_mask = Xraw[:, -1, 19] > BOLUS_TH
    res["post_bolus"] = {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
    if bolus_mask.any():
        res["post_bolus"] = {"MAE": mae(y[bolus_mask], y_pred[bolus_mask]),
                             "RMSE": rmse(y[bolus_mask], y_pred[bolus_mask]),
                             "R2": r2(y[bolus_mask], y_pred[bolus_mask])}
    hours = atan2_to_hour(Xraw[:, -1, 20], Xraw[:, -1, 21])
    night_mask = (hours >= NIGHT_HOURS[0]) & (hours < NIGHT_HOURS[1])
    res["night"] = {"MAE": np.nan, "RMSE": np.nan, "R2": np.nan}
    if night_mask.any():
        res["night"] = {"MAE": mae(y[night_mask], y_pred[night_mask]),
                        "RMSE": rmse(y[night_mask], y_pred[night_mask]),
                        "R2": r2(y[night_mask], y_pred[night_mask])}
    pd.DataFrame({"y_true": y, "y_pred": y_pred}).to_csv(
        os.path.join(OUT_DIR,f"baseline_gbdt_{name}.csv"), index=False)
    return res

metrics_gbdt = {
    "impl": impl,
    "val":  eval_gbdt("val",  Xva_df, Xva_b, yva_b),
    "test": eval_gbdt("test", Xte_df, Xte_b, yte_b),
}
with open(os.path.join(OUT_DIR,"metrics_gbdt.json"),"w") as f:
    json.dump(metrics_gbdt, f, indent=2)
print("GBDT baseline completed, implementation:", impl)

print("\n✅ All completed. Output directory:", os.path.abspath(OUT_DIR))
