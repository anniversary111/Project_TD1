import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Config
BACKBONE_METRICS_PATH = 'backbone/metrics_backbone.json'
LORA_METRICS_PATH = 'lora/lora_update6_plus/metrics_lora.json'
LORA_PREDS_PATH = 'lora/lora_update6_plus/preds_lora.csv'
LORA_RANK_RESULTS_PATH = None
# Try to find a results_rank file
try:
    cand = [f for f in os.listdir('lora/lora_update6_plus') if f.startswith('results_rank_') and f.endswith('.json')]
    if cand:
        LORA_RANK_RESULTS_PATH = os.path.join('lora/lora_update6_plus', sorted(cand)[-1])
except Exception:
    LORA_RANK_RESULTS_PATH = None

OUT_DIR = 'visualization'
os.makedirs(OUT_DIR, exist_ok=True)

# Style
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style('whitegrid')
sns.set_context('talk')

# Load
with open(LORA_METRICS_PATH, 'r') as f:
    lora_metrics = json.load(f)
with open(BACKBONE_METRICS_PATH, 'r') as f:
    backbone_metrics = json.load(f)
rank_results = None
if LORA_RANK_RESULTS_PATH and os.path.exists(LORA_RANK_RESULTS_PATH):
    with open(LORA_RANK_RESULTS_PATH, 'r') as f:
        rank_results = json.load(f)

preds = None
if os.path.exists(LORA_PREDS_PATH):
    preds = pd.read_csv(LORA_PREDS_PATH)

# Helpers

def get_patient_df():
    rows = []
    for pid, rec in lora_metrics['per_patient'].items():
        test = rec.get('test', {})
        r0 = rec.get('r0_test', {})
        def safe(m, k):
            return m.get(k, {}).get('MAE', np.nan)
        row = {
            'pid': pid,
            'mae_lora': safe(test, 'overall'),
            'mae_backbone': safe(r0, 'overall'),
            'd_mae': safe(r0, 'overall') - safe(test, 'overall'),
            'mae_lora_night': safe(test, 'night'),
            'mae_backbone_night': safe(r0, 'night'),
            'd_mae_night': safe(r0, 'night') - safe(test, 'night'),
            'mae_lora_bolus': safe(test, 'post_bolus'),
            'mae_backbone_bolus': safe(r0, 'post_bolus'),
            'd_mae_bolus': safe(r0, 'post_bolus') - safe(test, 'post_bolus'),
            'is_long_tail': bool(rec.get('hparams', {}).get('is_long_tail', False)),
            'rank': rec.get('hparams', {}).get('rank', np.nan),
            'n_train': rec.get('N', {}).get('train', np.nan),
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values('d_mae', ascending=False)

patient_df = get_patient_df()

# 1) Waterfall plot (sorted bar)
fig, ax = plt.subplots(figsize=(16, 8))
colors = ['green' if x > 0 else 'red' for x in patient_df['d_mae']]
sns.barplot(x='pid', y='d_mae', data=patient_df, ax=ax, palette=colors)
ax.set_title('Per-Patient ΔMAE (Backbone − LoRA v6+), Sorted')
ax.set_xlabel('Patient ID'); ax.set_ylabel('ΔMAE (mmol/L)')
ax.axhline(0, color='black', linewidth=1)
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'figure_4_3a_patient_waterfall_v6plus.png'), dpi=300)
plt.close()

# 2) Violin distribution by group and slice
melt_df = patient_df.melt(id_vars=['pid','is_long_tail'], value_vars=['d_mae','d_mae_night','d_mae_bolus'], var_name='slice', value_name='delta')
melt_df['slice'] = melt_df['slice'].map({'d_mae':'Overall','d_mae_night':'Night','d_mae_bolus':'Post-bolus'})
fig, ax = plt.subplots(figsize=(14, 8))
sns.violinplot(data=melt_df, x='slice', y='delta', hue='is_long_tail', split=True, palette={True:'lightcoral', False:'skyblue'}, ax=ax)
ax.axhline(0, color='black', linewidth=1)
ax.set_title('ΔMAE Distribution by Group and Slice')
ax.set_xlabel('Slice'); ax.set_ylabel('ΔMAE (mmol/L)')
ax.legend(title='Long-tail')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'figure_4_3b_delta_distribution_by_group_v6plus.png'), dpi=300)
plt.close()

# 3) Calibration small multiples + slope histogram
if preds is not None and len(preds):
    df_te = preds[preds['split']=='test'].copy()
    # small multiples: per patient bin true y
    pids = sorted(df_te['pid'].unique(), key=lambda x: int(''.join([c for c in str(x) if c.isdigit()]) or -1))
    cols = 5
    rows = int(np.ceil(len(pids)/cols)) if len(pids) else 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.5, rows*3.2), sharex=True, sharey=True)
    axes = np.array(axes).reshape(rows, cols)
    slopes = []
    for i, pid in enumerate(pids):
        ax = axes[i//cols, i%cols]
        d = df_te[df_te['pid']==pid]
        if len(d) < 50:
            ax.text(0.5,0.5,'N<50',ha='center',va='center'); ax.set_axis_off(); continue
        # bin by true y
        y = d['y_true'].to_numpy()
        p = d['y_pred'].to_numpy()
        bins = np.linspace(y.min(), y.max(), 8)
        idx = np.digitize(y, bins)
        xs = []; ys = []
        for b in range(1, len(bins)):
            m = idx==b
            if m.sum()>=10:
                xs.append(y[m].mean()); ys.append(p[m].mean())
        if xs:
            xs = np.array(xs); ys = np.array(ys)
            ax.plot(xs, ys, 'o-', color='tab:blue', linewidth=1)
            ax.plot(xs, xs, '--', color='black', linewidth=0.8)
            # slope via OLS
            xm, ym = xs.mean(), ys.mean()
            varx = np.var(xs)+1e-6
            slope = np.mean((xs-xm)*(ys-ym))/varx
            slopes.append(slope)
        ax.set_title(str(pid), fontsize=9)
    # turn off extra axes
    for j in range(i+1, rows*cols):
        axes[j//cols, j%cols].set_axis_off()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'figure_4_3c_calibration_small_multiples_v6plus.png'), dpi=300)
    plt.close()

    # slope histogram
    if slopes:
        fig, ax = plt.subplots(figsize=(8,5))
        sns.histplot(slopes, bins=12, kde=True, color='gray', ax=ax)
        ax.axvline(1.0, color='red', linestyle='--', label='Ideal slope=1')
        ax.set_title('Calibration Slopes (Per Patient)')
        ax.set_xlabel('Slope'); ax.set_ylabel('Count')
        ax.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, 'figure_4_3d_calibration_slope_hist_v6plus.png'), dpi=300)
        plt.close()

# 4) Bland–Altman
if preds is not None and len(preds):
    d = preds[preds['split']=='test']
    y = d['y_true'].to_numpy(); p = d['y_pred'].to_numpy()
    mean = (y+p)/2.0; diff = p-y
    mu = diff.mean(); sd = diff.std()
    fig, ax = plt.subplots(figsize=(10,6))
    ax.scatter(mean, diff, s=8, alpha=0.4, color='tab:blue')
    ax.axhline(mu, color='red', linestyle='-', label=f'Mean={mu:.3f}')
    ax.axhline(mu+1.96*sd, color='orange', linestyle='--', label=f'+1.96SD={mu+1.96*sd:.3f}')
    ax.axhline(mu-1.96*sd, color='orange', linestyle='--', label=f'-1.96SD={mu-1.96*sd:.3f}')
    ax.set_title('Bland–Altman Plot (Test)')
    ax.set_xlabel('Mean of True and Pred (mmol/L)')
    ax.set_ylabel('Pred − True (mmol/L)')
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'figure_4_3e_bland_altman_v6plus.png'), dpi=300)
    plt.close()

# 5) Error vs BG bins (with clinical bins)
if preds is not None and len(preds):
    d = preds[preds['split']=='test']
    bins = [-np.inf, 3.9, 7.8, 13.9, np.inf]
    labels = ['<3.9','3.9–7.8','7.8–13.9','>13.9']
    d['bg_bin'] = pd.cut(d['y_true'], bins=bins, labels=labels)
    grp = d.groupby('bg_bin').apply(lambda g: np.mean(np.abs(g['y_pred']-g['y_true'])))
    fig, ax = plt.subplots(figsize=(9,5))
    sns.barplot(x=grp.index, y=grp.values, color='gray', ax=ax)
    ax.set_title('MAE by BG Zone (Test, LoRA v6+)')
    ax.set_xlabel('BG Zone (mmol/L)'); ax.set_ylabel('MAE (mmol/L)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'figure_4_3f_error_by_bg_bins_v6plus.png'), dpi=300)
    plt.close()

# 6) Hourly error heatmap
if preds is not None and len(preds):
    d = preds[preds['split']=='test']
    # we have hour column
    if 'hour' in d.columns:
        grp = d.groupby('hour').apply(lambda g: np.mean(np.abs(g['y_pred']-g['y_true'])))
        fig, ax = plt.subplots(figsize=(12,4))
        sns.heatmap(np.array(grp.values).reshape(1,-1), cmap='Greys', cbar=True, ax=ax)
        ax.set_yticks([]); ax.set_xticks(np.arange(len(grp))+0.5)
        ax.set_xticklabels(grp.index.astype(int), rotation=0)
        ax.set_title('Hourly MAE (Test, LoRA v6+)')
        plt.tight_layout()
        plt.savefig(os.path.join(OUT_DIR, 'figure_4_3g_hourly_error_heatmap_v6plus.png'), dpi=300)
        plt.close()

# 7) Rank screening small multiples
if rank_results is not None and isinstance(rank_results, dict):
    # rank_results: {pid: {screen: [{rank, val_mae}, ...], chosen_rank: int, is_long_tail: bool}}
    items = list(rank_results.items())
    cols = 5
    rows = int(np.ceil(len(items)/cols)) if items else 1
    fig, axes = plt.subplots(rows, cols, figsize=(cols*3.2, rows*3.0), sharex=False, sharey=True)
    axes = np.array(axes).reshape(rows, cols)
    for i, (pid, rec) in enumerate(items):
        ax = axes[i//cols, i%cols]
        scr = rec.get('screen', [])
        if not scr:
            ax.text(0.5,0.5,'No screen',ha='center',va='center'); ax.set_axis_off(); continue
        rs = [s.get('rank') for s in scr]; vs = [s.get('val_mae') for s in scr]
        ax.plot(rs, vs, 'o-', color='tab:blue', markersize=3)
        if 'chosen_rank' in rec:
            ax.axvline(rec['chosen_rank'], color='red', linestyle='--', linewidth=0.8)
        ax.set_title(str(pid), fontsize=9)
        ax.set_xlabel('rank'); ax.set_ylabel('val MAE')
    for j in range(i+1, rows*cols):
        axes[j//cols, j%cols].set_axis_off()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'figure_4_4a_rank_screen_small_multiples_v6plus.png'), dpi=300)
    plt.close()

# 8) Pareto: rank vs ΔMAE (using chosen rank)
fig, ax = plt.subplots(figsize=(8,6))
sns.scatterplot(data=patient_df, x='rank', y='d_mae', hue='is_long_tail', style='is_long_tail', palette={True:'red', False:'blue'}, s=80, ax=ax)
ax.set_title('Chosen Rank vs ΔMAE'); ax.set_xlabel('Rank (r)'); ax.set_ylabel('ΔMAE (mmol/L)')
ax.axhline(0, color='black', linewidth=1)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'figure_4_4b_pareto_rank_gain_v6plus.png'), dpi=300)
plt.close()

# 9) Patient × Slice ΔMAE heatmap
heat_df = patient_df[['pid','d_mae','d_mae_night','d_mae_bolus']].copy()
heat_df = heat_df.set_index('pid').rename(columns={'d_mae':'Overall','d_mae_night':'Night','d_mae_bolus':'Post-bolus'})
fig, ax = plt.subplots(figsize=(8, max(4, 0.4*len(heat_df))))
sns.heatmap(heat_df, cmap='Greys', annot=False, cbar=True, ax=ax)
ax.set_title('ΔMAE Heatmap by Patient and Slice')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'figure_4_4c_patient_slice_heatmap_v6plus.png'), dpi=300)
plt.close()

# 10) Rank distribution table
rank_counts = patient_df.groupby('rank').size().reset_index(name='count')
# compute mean gains per rank
gain_by_rank = patient_df.groupby('rank')[['d_mae','d_mae_night','d_mae_bolus']].mean().reset_index()
rank_tbl = pd.merge(rank_counts, gain_by_rank, on='rank', how='outer').fillna(0)
# manual markdown
cols = ['rank','count','d_mae','d_mae_night','d_mae_bolus']
header = '| ' + ' | '.join(['Rank','N','ΔMAE (Overall)','ΔMAE (Night)','ΔMAE (Post-bolus)']) + ' |'
sep = '| ' + ' | '.join(['---']*5) + ' |'
lines = [header, sep]
for _, r in rank_tbl[cols].iterrows():
    lines.append('| ' + ' | '.join([
        str(int(r['rank'])) if not pd.isna(r['rank']) else 'NA',
        str(int(r['count'])), f"{r['d_mae']:.3f}", f"{r['d_mae_night']:.3f}", f"{r['d_mae_bolus']:.3f}"]) + ' |')
with open(os.path.join(OUT_DIR, 'table_4_4a_rank_distribution_gain_v6plus.md'), 'w') as f:
    f.write('\n'.join(lines))

# 11) Long-tail criteria stats table
lt_flags = []
for pid, rec in lora_metrics['per_patient'].items():
    hp = rec.get('hparams', {})
    screen = hp.get('screen', {})
    lt_flags.append({
        'pid': pid,
        'is_long_tail': bool(hp.get('is_long_tail', False)),
        'n_train': rec.get('N', {}).get('train', np.nan),
        'r0_mae': float(hp.get('r0_mae', np.nan)) if 'r0_mae' in hp else np.nan,
        'imp8': float(screen.get('imp8', np.nan)),
        'imp16': float(screen.get('imp16', np.nan)),
        'imp32': float(screen.get('imp32', np.nan)),
    })
lt_df = pd.DataFrame(lt_flags)
# simple counts
total = len(lt_df)
num_lt = int(lt_df['is_long_tail'].sum())
num_nonlt = total - num_lt
header = '| Class | Count | Share |'
sep = '| --- | --- | --- |'
lines = [header, sep]
lines.append(f"| Long-tail | {num_lt} | {num_lt/total:.2%} |")
lines.append(f"| Non-long-tail | {num_nonlt} | {num_nonlt/total:.2%} |")
with open(os.path.join(OUT_DIR, 'table_4_4b_longtail_criteria_stats_v6plus.md'), 'w') as f:
    f.write('\n'.join(lines))

print('Generated extra v6+ assets in visualization/.')
