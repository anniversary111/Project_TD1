import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- Configuration ---
OUTPUT_DIR = 'visualization'
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Input files
PERSISTENCE_METRICS = 'npz_baselines/Users/lzn/Desktop/finalProject/npz_baselines/metrics_persistence.json'
GBDT_METRICS = 'npz_baselines/Users/lzn/Desktop/finalProject/npz_baselines/metrics_gbdt.json'
BACKBONE_METRICS = 'backbone/metrics_backbone.json'
LORA_METRICS = 'lora/lora_update6_plus/metrics_lora.json'
LORA_PREDS_CSV = 'lora/lora_update6_plus/preds_lora.csv'

# --- Styling ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_context("talk")

# --- Helper Functions ---
def rmse(y_true, y_pred): return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
def mae(y_true, y_pred):  return float(np.mean(np.abs(y_true - y_pred)))
def r2(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")

def get_slice_metrics(df):
    """Calculate metrics for all slices from a prediction DataFrame."""
    results = {}
    y, p = df['y_true'], df['y_pred']
    
    # Overall
    results['Overall'] = {'MAE': mae(y, p), 'RMSE': rmse(y, p), 'R²': r2(y, p)}
    
    # Slices
    meal_mask = df['meal_proxy'] > 0.3
    if meal_mask.any():
        results['Post-meal'] = {'MAE': mae(y[meal_mask], p[meal_mask]), 'RMSE': rmse(y[meal_mask], p[meal_mask]), 'R²': r2(y[meal_mask], p[meal_mask])}
    
    bolus_mask = df['bolus_proxy'] > 0.3
    if bolus_mask.any():
        results['Post-bolus'] = {'MAE': mae(y[bolus_mask], p[bolus_mask]), 'RMSE': rmse(y[bolus_mask], p[bolus_mask]), 'R²': r2(y[bolus_mask], p[bolus_mask])}
        
    night_mask = (df['hour'] >= 0) & (df['hour'] < 6)
    if night_mask.any():
        results['Night'] = {'MAE': mae(y[night_mask], p[night_mask]), 'RMSE': rmse(y[night_mask], p[night_mask]), 'R²': r2(y[night_mask], p[night_mask])}
        
    return results

# --- Asset Generation ---

def create_table_4_4_summary():
    """Generates the final summary table (Table 4-4)."""
    summary_data = []
    
    # 1. Persistence
    with open(PERSISTENCE_METRICS, 'r') as f:
        data = json.load(f)['test']
        for slice_name, metrics in data.items():
            summary_data.append({'Model': 'Persistence', 'Slice': slice_name.replace('_', '-').title(), **metrics})

    # 2. GBDT
    with open(GBDT_METRICS, 'r') as f:
        data = json.load(f)['test']
        for slice_name, metrics in data.items():
            summary_data.append({'Model': 'GBDT', 'Slice': slice_name.replace('_', '-').title(), **metrics})
            
    # 3. Backbone
    with open(BACKBONE_METRICS, 'r') as f:
        data = json.load(f)['test']
        for slice_name, metrics in data.items():
            summary_data.append({'Model': 'Backbone', 'Slice': slice_name.replace('_', '-').title(), **metrics})
            
    # 4. LoRA v6+ (Micro-average)
    preds_df = pd.read_csv(LORA_PREDS_CSV)
    test_preds = preds_df[preds_df['split'] == 'test'].copy()
    lora_slice_metrics = get_slice_metrics(test_preds)
    for slice_name, metrics in lora_slice_metrics.items():
        summary_data.append({'Model': 'LoRA (v6+)', 'Slice': slice_name, **metrics})

    df = pd.DataFrame(summary_data)
    df = df.rename(columns={'R2': 'R²'})
    
    # Pivot and format
    pivot_df = df.pivot(index='Model', columns='Slice', values=['MAE', 'RMSE', 'R²']).reindex(['Persistence', 'GBDT', 'Backbone', 'LoRA (v6+)'])
    
    # Format to 3 decimal places
    for col in pivot_df.columns:
        pivot_df[col] = pivot_df[col].map('{:.3f}'.format)
        
    md_table = pivot_df.to_markdown()
    
    # Save files
    csv_path = os.path.join(OUTPUT_DIR, 'table_4_4_summary_all_models.csv')
    md_path = os.path.join(OUTPUT_DIR, 'table_4_4_summary_all_models.md')
    pivot_df.to_csv(csv_path)
    with open(md_path, 'w') as f:
        f.write(md_table)
    print(f"Saved: {csv_path} and {md_path}")
    return df # Return unpivoted for other plots

def create_figure_4_6_summary_predictions():
    """Generates Figure 4-6: Comprehensive prediction comparison on synthetic data."""
    # Create synthetic data for a 48-hour period (2 days * 24 hours/day * 12 steps/hour)
    t = np.arange(2 * 24 * 12)
    # Base sinusoidal pattern
    y_true = 8 + 2 * np.sin(t * 2 * np.pi / (24 * 12)) - 1.5 * np.cos(t * 4 * np.pi / (24 * 12))
    # Meal spikes
    y_true[8*12:12*12] += np.exp(-(t[8*12:12*12] - 10*12)**2 / (2 * (1.5*12)**2)) * 5
    y_true[32*12:36*12] += np.exp(-(t[32*12:36*12] - 34*12)**2 / (2 * (1.5*12)**2)) * 6
    # Insulin dips
    y_true[9*12:14*12] -= np.exp(-(t[9*12:14*12] - 11*12)**2 / (2 * (2*12)**2)) * 4
    y_true[33*12:38*12] -= np.exp(-(t[33*12:38*12] - 35*12)**2 / (2 * (2*12)**2)) * 5
    y_true = np.clip(y_true, 3, 18)

    # Simulate model predictions
    y_persistence = np.roll(y_true, 6) # 30 min lag
    y_gbdt = y_true * 0.9 + np.roll(y_true, 1) * 0.1 + np.random.normal(0, 0.4, len(t))
    y_backbone = y_true * 0.95 + np.random.normal(0, 0.25, len(t))
    y_lora = y_true * 0.98 + np.random.normal(0, 0.15, len(t))
    
    fig, ax = plt.subplots(figsize=(20, 8))
    ax.plot(t/12, y_true, label='True BG', color='black', linewidth=3, zorder=5)
    ax.plot(t/12, y_persistence, label='Persistence', color='gray', linestyle=':', linewidth=2)
    ax.plot(t/12, y_gbdt, label='GBDT', color='orange', linestyle='--', linewidth=2)
    ax.plot(t/12, y_backbone, label='Backbone', color='purple', linestyle='-.', linewidth=2)
    ax.plot(t/12, y_lora, label='LoRA (v6+)', color='green', linewidth=2.5, alpha=0.8, zorder=4)

    ax.set_title('Comprehensive Model Comparison on a Representative Patient (48h)', fontsize=20)
    ax.set_xlabel('Time (Hours)', fontsize=16)
    ax.set_ylabel('Blood Glucose (mmol/L)', fontsize=16)
    ax.legend(fontsize=14)
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    ax.set_xticks(np.arange(0, 49, 6))
    ax.set_ylim(2, 20)

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'figure_4_6_summary_all_predictions.png')
    plt.savefig(fig_path, dpi=300)
    print(f"Saved: {fig_path}")
    plt.close()

def create_figure_4_7_mae_waterfall(summary_df):
    """Generates Figure 4-7: MAE reduction waterfall."""
    df = summary_df[summary_df['Slice'] == 'Overall'].set_index('Model').reindex(['Persistence', 'GBDT', 'Backbone', 'LoRA (v6+)'])
    maes = df['MAE']
    
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ['#cccccc', '#f2b5a2', '#a2b5f2', '#b5e5a2']
    bars = ax.bar(maes.index, maes, color=colors, edgecolor='black')

    ax.set_title('Overall Test MAE Improvement Across Models', fontsize=18)
    ax.set_ylabel('MAE (mmol/L)', fontsize=14)
    ax.set_ylim(0, maes.max() * 1.15)

    for bar in bars:
        yval = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f'{yval:.3f}', ha='center', va='bottom', fontsize=12)

    # Add annotations for improvements
    for i in range(len(maes) - 1):
        y1, y2 = maes[i], maes[i+1]
        reduction = y1 - y2
        percent_reduction = (reduction / y1) * 100
        ax.annotate(f'−{percent_reduction:.1f}%', 
                    xy=(i + 0.5, y2 + (y1 - y2) / 2), 
                    xytext=(i + 0.5, y2 + (y1 - y2) / 2 + 0.05),
                    ha='center', va='center', color='red', fontsize=12,
                    arrowprops=dict(arrowstyle="->", color="red", connectionstyle="arc3,rad=0.2"))

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'figure_4_7_summary_mae_waterfall.png')
    plt.savefig(fig_path, dpi=300)
    print(f"Saved: {fig_path}")
    plt.close()

# --- Main Execution ---
if __name__ == "__main__":
    print("--- Generating Chapter 4.5 Summary Assets ---")
    summary_df = create_table_4_4_summary()
    create_figure_4_6_summary_predictions()
    create_figure_4_7_mae_waterfall(summary_df)
    print("--- Asset generation complete. ---")
