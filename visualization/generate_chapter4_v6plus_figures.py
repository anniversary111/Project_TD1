import json
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# --- Configuration ---
BACKBONE_METRICS_PATH = 'backbone/metrics_backbone.json'
LORA_METRICS_PATH = 'lora/lora_update6_plus/metrics_lora.json'
LORA_RANK_RESULTS_PATH = 'lora/lora_update6_plus/results_rank_20250825-215021.json'
OUTPUT_DIR = 'visualization'

os.makedirs(OUTPUT_DIR, exist_ok=True)

# --- Styling ---
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_context("talk")

# --- Data Loading ---
with open(BACKBONE_METRICS_PATH, 'r') as f:
    backbone_metrics = json.load(f)
with open(LORA_METRICS_PATH, 'r') as f:
    lora_metrics = json.load(f)
with open(LORA_RANK_RESULTS_PATH, 'r') as f:
    rank_results = json.load(f)

# --- Helper Function ---
def get_patient_metrics_df():
    """Extracts per-patient metrics into a DataFrame."""
    data = []
    for pid, results in lora_metrics['per_patient'].items():
        # LoRA results
        lora_mae = results['test']['overall']['MAE']
        lora_mae_night = results['test']['night']['MAE']
        lora_mae_bolus = results['test']['post_bolus']['MAE']
        
        # Backbone results are stored in the r0_test key within the LoRA metrics
        backbone_results = results.get('r0_test', {})
        backbone_mae = backbone_results.get('overall', {}).get('MAE', np.nan)
        backbone_mae_night = backbone_results.get('night', {}).get('MAE', np.nan)
        backbone_mae_bolus = backbone_results.get('post_bolus', {}).get('MAE', np.nan)

        # Rank and long-tail info
        is_long_tail = results.get('hparams', {}).get('is_long_tail', False)
        chosen_rank = results.get('hparams', {}).get('rank', 'N/A')
        n_train = results.get('N', {}).get('train', 0)

        data.append({
            'pid': pid,
            'lora_mae': lora_mae,
            'backbone_mae': backbone_mae,
            'improvement': backbone_mae - lora_mae,
            'lora_mae_night': lora_mae_night,
            'backbone_mae_night': backbone_mae_night,
            'improvement_night': backbone_mae_night - lora_mae_night,
            'lora_mae_bolus': lora_mae_bolus,
            'backbone_mae_bolus': backbone_mae_bolus,
            'improvement_bolus': backbone_mae_bolus - lora_mae_bolus,
            'is_long_tail': is_long_tail,
            'chosen_rank': chosen_rank,
            'n_train': n_train
        })
    return pd.DataFrame(data).sort_values(by='improvement', ascending=False)

# --- Figure Generation ---

def create_figure_4_3_patient_improvements(df):
    """Generates Figure 4-3: Per-patient MAE Improvement (Bar plot only)."""
    fig, ax = plt.subplots(figsize=(16, 8))
    
    # Bar plot of improvements
    colors = ['green' if x > 0 else 'red' for x in df['improvement']]
    sns.barplot(x='pid', y='improvement', data=df, ax=ax, palette=colors, dodge=False)
    ax.set_title('Individual Patient MAE Improvement from Backbone to LoRA (v6+)', fontsize=18)
    ax.set_xlabel('Patient ID')
    ax.set_ylabel('MAE Improvement (mmol/L)')
    ax.tick_params(axis='x', rotation=45)
    ax.axhline(0, color='black', linestyle='-', linewidth=0.8) # Add a zero line for reference

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'figure_4_3_patient_improvements_v6plus.png')
    plt.savefig(fig_path, dpi=300)
    print(f"Saved: {fig_path}")
    plt.close()

def create_figure_4_4_rank_analysis(df):
    """Generates Figure 4-4: Adaptive Rank Selection Analysis."""
    fig, ax = plt.subplots(figsize=(14, 8))
    
    sns.scatterplot(
        data=df,
        x='n_train',
        y='chosen_rank',
        hue='is_long_tail',
        size='improvement',
        sizes=(50, 500),
        style='is_long_tail',
        palette={True: 'red', False: 'blue'},
        ax=ax
    )
    
    ax.set_title('Adaptive LoRA Rank Selection vs. Training Data Size', fontsize=18)
    ax.set_xlabel('Number of Training Samples')
    ax.set_ylabel('Chosen LoRA Rank (r)')
    ax.set_yticks(sorted(df['chosen_rank'].unique()))
    ax.legend(title='Patient Type & Improvement', loc='best')
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'figure_4_4_rank_analysis_v6plus.png')
    plt.savefig(fig_path, dpi=300)
    print(f"Saved: {fig_path}")
    plt.close()
    
def create_table_4_3_longtail_comparison(df):
    """Generates Table 4-3: Long-tail vs. Non-long-tail Performance."""
    grouped = df.groupby('is_long_tail')
    
    summary = grouped.agg(
        num_patients=('pid', 'count'),
        avg_mae=('lora_mae', 'mean'),
        avg_improvement=('improvement', 'mean'),
        avg_mae_night=('lora_mae_night', 'mean'),
        avg_improvement_night=('improvement_night', 'mean'),
        avg_mae_bolus=('lora_mae_bolus', 'mean'),
        avg_improvement_bolus=('improvement_bolus', 'mean')
    ).reset_index()

    summary['is_long_tail'] = summary['is_long_tail'].map({True: 'Long-tail', False: 'Non-long-tail'})
    summary = summary.rename(columns={
        'is_long_tail': 'Patient Group',
        'num_patients': 'N',
        'avg_mae': 'MAE (Overall)',
        'avg_improvement': 'ΔMAE (Overall)',
        'avg_mae_night': 'MAE (Night)',
        'avg_improvement_night': 'ΔMAE (Night)',
        'avg_mae_bolus': 'MAE (Post-bolus)',
        'avg_improvement_bolus': 'ΔMAE (Post-bolus)'
    })
    
    # Manual Markdown Table Generation
    header = f"| {' | '.join(summary.columns)} |"
    separator = f"| {' | '.join(['---'] * len(summary.columns))} |"
    body = []
    for _, row in summary.iterrows():
        row_values = []
        for col in summary.columns:
            val = row[col]
            if isinstance(val, float):
                row_values.append(f"{val:.3f}")
            else:
                row_values.append(str(val))
        body.append(f"| {' | '.join(row_values)} |")

    md_table = "\n".join([header, separator] + body)
    
    table_path = os.path.join(OUTPUT_DIR, 'table_4_3_longtail_comparison_v6plus.md')
    with open(table_path, 'w') as f:
        f.write(md_table)
    print(f"Saved: {table_path}")
    return md_table


def create_figure_4_5_slice_improvements(df):
    """Generates Figure 4-5: MAE Improvement on Critical Slices."""
    df_melt = df.melt(
        id_vars=['pid', 'is_long_tail'],
        value_vars=['improvement_night', 'improvement_bolus'],
        var_name='slice',
        value_name='mae_improvement'
    )
    df_melt['slice'] = df_melt['slice'].map({'improvement_night': 'Night', 'improvement_bolus': 'Post-bolus'})

    fig, ax = plt.subplots(figsize=(16, 9))
    sns.boxplot(
        data=df_melt,
        x='slice',
        y='mae_improvement',
        hue='is_long_tail',
        palette={True: 'lightcoral', False: 'skyblue'},
        ax=ax
    )
    
    ax.axhline(0, color='black', linestyle='--', linewidth=1)
    ax.set_title('MAE Improvement on Critical Slices by Patient Group', fontsize=18)
    ax.set_xlabel('Clinical Slice')
    ax.set_ylabel('MAE Improvement (mmol/L)')
    ax.legend(title='Patient Group', labels=['Non-long-tail', 'Long-tail'])

    plt.tight_layout()
    fig_path = os.path.join(OUTPUT_DIR, 'figure_4_5_slice_improvements_v6plus.png')
    plt.savefig(fig_path, dpi=300)
    print(f"Saved: {fig_path}")
    plt.close()


# --- Main Execution ---
if __name__ == "__main__":
    patient_df = get_patient_metrics_df()
    
    # Generate assets for sections 4.3 and 4.4
    create_figure_4_3_patient_improvements(patient_df)
    create_figure_4_4_rank_analysis(patient_df)
    create_table_4_3_longtail_comparison(patient_df)
    create_figure_4_5_slice_improvements(patient_df)
    
    print("\n--- Summary ---")
    lora_micro = lora_metrics['aggregate']['test_micro']['overall']
    lora_macro = lora_metrics['aggregate']['test_macro']['overall']
    
    # Get backbone micro from LoRA file's r0 aggregate, if it exists, otherwise fall back.
    # Note: A full r0 aggregate isn't saved, so we must recalculate or use the main backbone file.
    # For simplicity here, we'll use the main backbone file's micro average as the reference.
    with open(BACKBONE_METRICS_PATH, 'r') as f:
        backbone_metrics_agg = json.load(f)
    backbone_micro = backbone_metrics_agg['test']['overall']

    print(f"Backbone Test Micro MAE: {backbone_micro['MAE']:.3f}")
    print(f"LoRA v6+ Test Micro MAE: {lora_micro['MAE']:.3f} (Improvement: {backbone_micro['MAE'] - lora_micro['MAE']:.3f})")
    print(f"LoRA v6+ Test Macro MAE: {lora_macro['MAE']:.3f}")
