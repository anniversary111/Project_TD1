#!/usr/bin/env python3
"""
生成图3-6：LoRA注入Transformer编码器层示意图
展示LoRA如何在Transformer的关键位置注入低秩适配模块
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, ConnectionPatch, Rectangle
import numpy as np

# 设置英文字体
plt.rcParams['font.family'] = 'DejaVu Sans'

def create_lora_injection_diagram():
    """创建LoRA注入Transformer编码器示意图"""
    
    fig, ax = plt.subplots(1, 1, figsize=(16, 12))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12)
    ax.axis('off')
    
    # 定义颜色方案
    colors = {
        'frozen': '#E3F2FD',      # 浅蓝色 - 冻结层
        'lora': '#FFE0B2',        # 浅橙色 - LoRA模块
        'trainable': '#C8E6C9',   # 浅绿色 - 可训练
        'input': '#F3E5F5',       # 浅紫色 - 输入/输出
        'attention': '#FFCDD2',   # 浅红色 - 注意力
        'ffn': '#E1F5FE'          # 浅青色 - 前馈网络
    }
    
    # 左侧：传统Transformer编码器层
    ax.text(4, 11.5, 'Traditional Transformer Encoder Layer', 
           ha='center', va='center', fontsize=14, fontweight='bold')
    
    # 输入
    input_box = FancyBboxPatch((1, 10.5), 6, 0.5,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['input'],
                             edgecolor='black', linewidth=1.5)
    ax.add_patch(input_box)
    ax.text(4, 10.75, 'Input Sequence (B, T, d_model)', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # LayerNorm 1
    ln1_box = FancyBboxPatch((1.5, 9.7), 5, 0.4,
                           boxstyle="round,pad=0.05",
                           facecolor=colors['frozen'],
                           edgecolor='black', linewidth=1)
    ax.add_patch(ln1_box)
    ax.text(4, 9.9, 'LayerNorm', ha='center', va='center', fontsize=9)
    
    # Multi-Head Self-Attention
    mhsa_box = FancyBboxPatch((1.5, 8.7), 5, 0.6,
                            boxstyle="round,pad=0.05",
                            facecolor=colors['attention'],
                            edgecolor='black', linewidth=1.5)
    ax.add_patch(mhsa_box)
    ax.text(4, 9.0, 'Multi-Head Self-Attention\n(Q, K, V projections + Output proj)', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Residual Connection 1
    ax.annotate('', xy=(0.8, 9.0), xytext=(0.8, 10.75),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue'))
    ax.text(0.3, 9.9, 'Residual\nConnection', ha='center', va='center', 
           fontsize=8, rotation=90)
    
    # Add operation 1
    add1_box = FancyBboxPatch((1.5, 7.9), 5, 0.4,
                            boxstyle="round,pad=0.05",
                            facecolor=colors['frozen'],
                            edgecolor='black', linewidth=1)
    ax.add_patch(add1_box)
    ax.text(4, 8.1, 'Add & Norm', ha='center', va='center', fontsize=9)
    
    # LayerNorm 2
    ln2_box = FancyBboxPatch((1.5, 7.1), 5, 0.4,
                           boxstyle="round,pad=0.05",
                           facecolor=colors['frozen'],
                           edgecolor='black', linewidth=1)
    ax.add_patch(ln2_box)
    ax.text(4, 7.3, 'LayerNorm', ha='center', va='center', fontsize=9)
    
    # Feed Forward Network
    ffn_box = FancyBboxPatch((1.5, 6.1), 5, 0.6,
                           boxstyle="round,pad=0.05",
                           facecolor=colors['ffn'],
                           edgecolor='black', linewidth=1.5)
    ax.add_patch(ffn_box)
    ax.text(4, 6.4, 'Feed Forward Network\n(Linear1 + ReLU + Linear2)', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Residual Connection 2
    ax.annotate('', xy=(0.8, 6.4), xytext=(0.8, 8.1),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue'))
    
    # Add operation 2
    add2_box = FancyBboxPatch((1.5, 5.3), 5, 0.4,
                            boxstyle="round,pad=0.05",
                            facecolor=colors['frozen'],
                            edgecolor='black', linewidth=1)
    ax.add_patch(add2_box)
    ax.text(4, 5.5, 'Add & Norm', ha='center', va='center', fontsize=9)
    
    # 输出
    output_box = FancyBboxPatch((1, 4.5), 6, 0.5,
                              boxstyle="round,pad=0.05",
                              facecolor=colors['input'],
                              edgecolor='black', linewidth=1.5)
    ax.add_patch(output_box)
    ax.text(4, 4.75, 'Output Sequence (B, T, d_model)', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 右侧：LoRA增强的编码器层
    ax.text(12, 11.5, 'LoRA-Enhanced Transformer Encoder Layer', 
           ha='center', va='center', fontsize=14, fontweight='bold')
    
    # 输入
    input_box2 = FancyBboxPatch((9, 10.5), 6, 0.5,
                              boxstyle="round,pad=0.05",
                              facecolor=colors['input'],
                              edgecolor='black', linewidth=1.5)
    ax.add_patch(input_box2)
    ax.text(12, 10.75, 'Input Sequence (B, T, d_model)', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # LayerNorm 1 (frozen)
    ln1_box2 = FancyBboxPatch((9.5, 9.7), 5, 0.4,
                            boxstyle="round,pad=0.05",
                            facecolor=colors['frozen'],
                            edgecolor='gray', linewidth=1, linestyle='--')
    ax.add_patch(ln1_box2)
    ax.text(12, 9.9, 'LayerNorm (Frozen)', ha='center', va='center', fontsize=9, style='italic')
    
    # Multi-Head Self-Attention with LoRA
    mhsa_box2 = FancyBboxPatch((9.5, 8.4), 5, 0.9,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['attention'],
                             edgecolor='black', linewidth=1.5)
    ax.add_patch(mhsa_box2)
    ax.text(12, 8.85, 'Multi-Head Self-Attention (Frozen)\n+ LoRA on Output Projection', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # LoRA模块详细展示
    lora_detail_box = FancyBboxPatch((10, 8.5), 4, 0.6,
                                   boxstyle="round,pad=0.03",
                                   facecolor=colors['lora'],
                                   edgecolor='orange', linewidth=2)
    ax.add_patch(lora_detail_box)
    ax.text(12, 8.8, 'LoRA: W₀ + ΔW = W₀ + BA\nrank r=8, α=16', 
           ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Residual + LoRA
    ax.annotate('', xy=(8.8, 8.85), xytext=(8.8, 10.75),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue'))
    
    # Add operation 1
    add1_box2 = FancyBboxPatch((9.5, 7.6), 5, 0.4,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['frozen'],
                             edgecolor='gray', linewidth=1, linestyle='--')
    ax.add_patch(add1_box2)
    ax.text(12, 7.8, 'Add & Norm (Frozen)', ha='center', va='center', fontsize=9, style='italic')
    
    # LayerNorm 2 (with BitFit)
    ln2_box2 = FancyBboxPatch((9.5, 6.8), 5, 0.4,
                            boxstyle="round,pad=0.05",
                            facecolor=colors['trainable'],
                            edgecolor='green', linewidth=1.5)
    ax.add_patch(ln2_box2)
    ax.text(12, 7.0, 'LayerNorm (BitFit: bias trainable)', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # Feed Forward Network with LoRA
    ffn_box2 = FancyBboxPatch((9.5, 5.8), 5, 0.6,
                            boxstyle="round,pad=0.05",
                            facecolor=colors['ffn'],
                            edgecolor='black', linewidth=1.5)
    ax.add_patch(ffn_box2)
    ax.text(12, 6.1, 'FFN (Frozen) + LoRA on Linear1 & Linear2', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # LoRA FFN详细展示
    lora_ffn_box = FancyBboxPatch((10, 5.9), 4, 0.4,
                                boxstyle="round,pad=0.03",
                                facecolor=colors['lora'],
                                edgecolor='orange', linewidth=2)
    ax.add_patch(lora_ffn_box)
    ax.text(12, 6.1, 'LoRA on Linear1 & Linear2', 
           ha='center', va='center', fontsize=8, fontweight='bold')
    
    # Residual Connection 2
    ax.annotate('', xy=(8.8, 6.1), xytext=(8.8, 7.8),
                arrowprops=dict(arrowstyle='->', lw=2, color='blue'))
    
    # Add operation 2 (with BitFit)
    add2_box2 = FancyBboxPatch((9.5, 5.0), 5, 0.4,
                             boxstyle="round,pad=0.05",
                             facecolor=colors['trainable'],
                             edgecolor='green', linewidth=1.5)
    ax.add_patch(add2_box2)
    ax.text(12, 5.2, 'Add & Norm (BitFit: bias trainable)', 
           ha='center', va='center', fontsize=9, fontweight='bold')
    
    # 输出
    output_box2 = FancyBboxPatch((9, 4.2), 6, 0.5,
                               boxstyle="round,pad=0.05",
                               facecolor=colors['input'],
                               edgecolor='black', linewidth=1.5)
    ax.add_patch(output_box2)
    ax.text(12, 4.45, 'Output Sequence (B, T, d_model)', 
           ha='center', va='center', fontsize=10, fontweight='bold')
    
    # 添加LoRA数学公式说明
    formula_box = FancyBboxPatch((1, 3.0), 14, 1.5,
                               boxstyle="round,pad=0.1",
                               facecolor='white',
                               edgecolor='black', linewidth=2)
    ax.add_patch(formula_box)
    
    formula_text = """LoRA (Low-Rank Adaptation) Mathematics:
For any linear layer W₀ ∈ ℝᵈˣᵏ, LoRA approximates the update ΔW with low-rank decomposition:
h = W₀x + ΔWx = W₀x + BAx
where B ∈ ℝᵈˣʳ, A ∈ ℝʳˣᵏ with rank r << min(d,k), and scaling factor α/r
Total trainable parameters per LoRA: r × (d + k), Original parameters: d × k"""
    
    ax.text(8, 3.75, formula_text, ha='center', va='center', 
           fontsize=11, fontweight='bold',
           bbox=dict(boxstyle="round,pad=0.3", facecolor='lightyellow', alpha=0.8))
    
    # 添加图例
    legend_elements = [
        mpatches.Patch(color=colors['frozen'], label='Frozen Parameters'),
        mpatches.Patch(color=colors['lora'], label='LoRA Modules'),
        mpatches.Patch(color=colors['trainable'], label='BitFit (Trainable Bias)'),
        mpatches.Patch(color=colors['attention'], label='Self-Attention'),
        mpatches.Patch(color=colors['ffn'], label='Feed Forward Network')
    ]
    
    ax.legend(handles=legend_elements, loc='upper right', 
             bbox_to_anchor=(0.98, 0.98), frameon=True, 
             fancybox=True, shadow=True)
    
    # 添加标题
    ax.text(8, 11.8, 'Figure 3-6: LoRA Injection in Transformer Encoder Layer', 
           ha='center', va='center', 
           fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('visualization/figure_3_6_lora_injection.png', 
                dpi=300, bbox_inches='tight', 
                facecolor='white', edgecolor='none')
    print("Figure 3-6 saved to: visualization/figure_3_6_lora_injection.png")
    
    return fig

if __name__ == "__main__":
    create_lora_injection_diagram()
    plt.show()
