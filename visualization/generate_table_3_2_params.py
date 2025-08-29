#!/usr/bin/env python3
"""
生成表3-2：不同模型的可训练参数量对比
基于backbone.py和lora_update5.py的实际配置计算参数量
"""

import pandas as pd
import numpy as np

def calculate_model_parameters():
    """
    计算不同模型的参数量
    基于代码中的实际配置：
    - d_model = 64
    - n_head = 4
    - n_layer = 4
    - ffn_dim = 256
    - input_channels = 24
    - LoRA rank = 8 (默认), 16, 24, 32 (对长尾患者)
    """
    
    # 模型配置
    d_model = 64
    n_head = 4
    n_layer = 4
    ffn_dim = 256
    input_channels = 24
    output_dim = 1
    
    # Backbone模型参数量计算
    def calculate_backbone_params():
        params = {}
        
        # 1. Input projection: Linear(24 -> 64)
        params['input_proj'] = input_channels * d_model + d_model  # W + b
        
        # 2. Positional encoding: 无可训练参数 (固定sin/cos)
        params['pos_encoding'] = 0
        
        # 3. Transformer Encoder Layers (4层)
        encoder_params_per_layer = 0
        
        # Multi-head self-attention per layer
        # Q, K, V projections: 3 * (d_model * d_model + d_model)
        qkv_params = 3 * (d_model * d_model + d_model)
        # Output projection: d_model * d_model + d_model
        out_proj_params = d_model * d_model + d_model
        attention_params = qkv_params + out_proj_params
        
        # Feed forward network per layer
        # Linear1: d_model -> ffn_dim, Linear2: ffn_dim -> d_model
        ffn_params = (d_model * ffn_dim + ffn_dim) + (ffn_dim * d_model + d_model)
        
        # Layer normalization (2 per layer): 2 * (d_model + d_model)  # gamma + beta
        ln_params = 2 * (d_model + d_model)
        
        encoder_params_per_layer = attention_params + ffn_params + ln_params
        params['encoder_layers'] = encoder_params_per_layer * n_layer
        
        # 4. Regression head: Linear(64 -> 1)
        params['regression_head'] = d_model * output_dim + output_dim
        
        total = sum(params.values())
        return params, total
    
    # LoRA参数量计算
    def calculate_lora_params(rank):
        """
        LoRA注入位置：
        1. model.proj: 24 -> 64
        2. 每个encoder层的self_attn.out_proj: 64 -> 64
        3. 每个encoder层的linear1: 64 -> 256  
        4. 每个encoder层的linear2: 256 -> 64
        总共: 1 + 4*3 = 13个注入点
        """
        lora_params = {}
        
        # 1. Input projection LoRA: r*(24 + 64)
        lora_params['input_proj'] = rank * (input_channels + d_model)
        
        # 2. 每层的attention output projection LoRA: r*(64 + 64)
        lora_params['attn_out_proj'] = n_layer * rank * (d_model + d_model)
        
        # 3. 每层的FFN linear1 LoRA: r*(64 + 256)
        lora_params['ffn_linear1'] = n_layer * rank * (d_model + ffn_dim)
        
        # 4. 每层的FFN linear2 LoRA: r*(256 + 64)
        lora_params['ffn_linear2'] = n_layer * rank * (ffn_dim + d_model)
        
        total_lora = sum(lora_params.values())
        return lora_params, total_lora
    
    # BitFit参数量计算
    def calculate_bitfit_params():
        """
        BitFit训练的bias参数：
        1. model.head.bias: 1个参数
        2. 最后一层encoder的norm1.bias和norm2.bias: 2*64 = 128个参数
        """
        bitfit_params = {}
        bitfit_params['head_bias'] = output_dim  # 回归头bias
        bitfit_params['last_layer_ln_bias'] = 2 * d_model  # 最后一层的2个LayerNorm bias
        
        total_bitfit = sum(bitfit_params.values())
        return bitfit_params, total_bitfit
    
    # Affine Calibration参数量
    def calculate_affine_params():
        """仿射校准层: y = a*x + b，2个参数"""
        return 2
    
    # 计算各种配置
    backbone_details, backbone_total = calculate_backbone_params()
    bitfit_details, bitfit_total = calculate_bitfit_params()
    affine_total = calculate_affine_params()
    
    # 创建参数对比表
    models_data = []
    
    # 1. Shared Backbone (从头训练)
    models_data.append({
        'Model Type': 'Shared Backbone',
        'Description': 'Transformer encoder trained from scratch on all patients',
        'Trainable Parameters': backbone_total,
        'Percentage of Backbone': 100.0,
        'Key Components': 'All parameters: proj + 4×encoder + head'
    })
    
    # 2. Full Fine-tuning (假设)
    models_data.append({
        'Model Type': 'Full Fine-tuning',
        'Description': 'All backbone parameters fine-tuned per patient',
        'Trainable Parameters': backbone_total,
        'Percentage of Backbone': 100.0,
        'Key Components': 'All backbone parameters (frozen→trainable)'
    })
    
    # 3. LoRA r=8 (大多数患者)
    lora8_details, lora8_total = calculate_lora_params(8)
    total_lora8 = lora8_total + bitfit_total + affine_total
    models_data.append({
        'Model Type': 'LoRA (rank=8)',
        'Description': 'Low-rank adaptation with BitFit and affine calibration',
        'Trainable Parameters': total_lora8,
        'Percentage of Backbone': round(total_lora8 / backbone_total * 100, 2),
        'Key Components': f'LoRA: {lora8_total}, BitFit: {bitfit_total}, Affine: {affine_total}'
    })
    
    # 4. LoRA r=16 (长尾患者备选)
    lora16_details, lora16_total = calculate_lora_params(16)
    total_lora16 = lora16_total + bitfit_total + affine_total
    models_data.append({
        'Model Type': 'LoRA (rank=16)',
        'Description': 'Higher rank for challenging long-tail patients',
        'Trainable Parameters': total_lora16,
        'Percentage of Backbone': round(total_lora16 / backbone_total * 100, 2),
        'Key Components': f'LoRA: {lora16_total}, BitFit: {bitfit_total}, Affine: {affine_total}'
    })
    
    # 5. LoRA r=32 (长尾患者最高配置)
    lora32_details, lora32_total = calculate_lora_params(32)
    total_lora32 = lora32_total + bitfit_total + affine_total
    models_data.append({
        'Model Type': 'LoRA (rank=32)',
        'Description': 'Maximum rank for most challenging patients (P05, P21)',
        'Trainable Parameters': total_lora32,
        'Percentage of Backbone': round(total_lora32 / backbone_total * 100, 2),
        'Key Components': f'LoRA: {lora32_total}, BitFit: {bitfit_total}, Affine: {affine_total}'
    })
    
    # 创建DataFrame
    df = pd.DataFrame(models_data)
    
    # 保存为CSV
    df.to_csv('visualization/table_3_2_parameter_comparison.csv', index=False)
    
    # 生成Markdown表格（手动创建，避免tabulate依赖）
    def create_markdown_table(df):
        lines = []
        lines.append("| " + " | ".join(df.columns) + " |")
        lines.append("|" + "|".join([" --- " for _ in df.columns]) + "|")
        for _, row in df.iterrows():
            lines.append("| " + " | ".join([str(val) for val in row.values]) + " |")
        return "\n".join(lines)
    
    markdown_table = create_markdown_table(df)
    
    # 保存Markdown版本
    with open('visualization/table_3_2_parameter_comparison.md', 'w', encoding='utf-8') as f:
        f.write("# Table 3-2: Trainable Parameter Comparison Across Different Models\n\n")
        f.write(markdown_table)
        f.write("\n\n## Detailed Parameter Breakdown\n\n")
        f.write(f"**Backbone Total Parameters:** {backbone_total:,}\n\n")
        f.write("**Backbone Components:**\n")
        for comp, count in backbone_details.items():
            f.write(f"- {comp}: {count:,}\n")
        f.write(f"\n**BitFit Parameters:** {bitfit_total}\n")
        f.write(f"**Affine Calibration Parameters:** {affine_total}\n")
        f.write("\n**LoRA Injection Points:** 13 total\n")
        f.write("- Input projection: 1\n")
        f.write("- Self-attention output projections: 4 (one per layer)\n") 
        f.write("- FFN linear1 layers: 4 (one per layer)\n")
        f.write("- FFN linear2 layers: 4 (one per layer)\n")
    
    print(f"Table 3-2 saved to:")
    print(f"  - visualization/table_3_2_parameter_comparison.csv")
    print(f"  - visualization/table_3_2_parameter_comparison.md")
    print(f"\nBackbone total parameters: {backbone_total:,}")
    print(f"LoRA r=8 parameters: {total_lora8:,} ({total_lora8/backbone_total*100:.2f}% of backbone)")
    
    return df, backbone_total

if __name__ == "__main__":
    df, total_params = calculate_model_parameters()
    print("\nParameter Comparison Table:")
    print(df.to_string(index=False))
