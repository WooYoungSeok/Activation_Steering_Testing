"""
analyze_feature_density.py
==========================
SAE feature density 분석

Feature density = 전체 입력 중 해당 feature가 활성화(>0)되는 비율
- density > 0.01 : 모델에게 중요하고 복합적인 feature일 가능성
- density ≈ 0    : 매우 드물게 활성화되는 specific feature

분석 대상 텍스트:
  1. Trait 설명 문장 (high/low × 3 traits = 48개)
  2. 설문 문항 (all_data_ItemKey.xlsx)
  → 총 N개 텍스트에 대해 SAE encode 후 density 계산

실행:
    python analyze_feature_density.py
    python analyze_feature_density.py --device cuda --use_4bit
"""

import argparse
import os
import torch
import numpy as np
import pandas as pd
from collections import Counter

from config import (
    MODEL_NAME, SAE_LAYER, SAE_D_SAE,
    TRAIT_DESCRIPTIONS, TRAITS, TRAIT_NAMES
)
from sae_loader import load_sae
from feature_finder import extract_layer_activations, compute_feature_activations
from data_loader import load_item_keys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MATH_DATASET_PATH = os.path.join(SCRIPT_DIR, 'math_dataset', 'gsm8k_add_task.parquet')


def gather_all_texts():
    """분석에 사용할 텍스트를 모두 수집"""
    texts = []

    # 1) Trait 설명 문장 (config.py)
    for trait in TRAITS:
        for level in ['high', 'low']:
            texts.extend(TRAIT_DESCRIPTIONS[(trait, level)])
    print(f"  Trait descriptions: {len(texts)}")

    # 2) 설문 문항
    items = load_item_keys()
    for item in items.values():
        texts.append(item.text)
    print(f"  + Survey items: {len(items)}")

    # 3) 수학 문제 (gsm8k platinum_prompt)
    if os.path.exists(MATH_DATASET_PATH):
        df = pd.read_parquet(MATH_DATASET_PATH)
        df = df[df['cleaning_status'] != 'rejected']
        math_prompts = df['platinum_prompt'].tolist()
        texts.extend(math_prompts)
        print(f"  + Math prompts (gsm8k): {len(math_prompts)}")
    else:
        print(f"  WARNING: {MATH_DATASET_PATH} not found, skipping math prompts")

    # 중복 제거
    texts = list(dict.fromkeys(texts))
    print(f"Total unique texts for density analysis: {len(texts)}")
    return texts


def analyze_density(feature_acts: np.ndarray):
    """
    feature_acts: (N_samples, D_sae) numpy array

    Returns:
        density: (D_sae,) 각 feature의 density (활성화 비율)
    """
    n_samples = feature_acts.shape[0]
    active_mask = feature_acts > 0  # (N, D_sae)
    density = active_mask.mean(axis=0)  # (D_sae,)
    return density


def print_density_report(density: np.ndarray, n_samples: int):
    """density 분포 통계 출력"""
    d_sae = len(density)

    print(f"\n{'='*60}")
    print(f"Feature Density Report")
    print(f"{'='*60}")
    print(f"SAE features (d_sae): {d_sae}")
    print(f"Number of samples:    {n_samples}")

    # 기본 통계
    n_never_active = (density == 0).sum()
    n_always_active = (density == 1.0).sum()
    active_density = density[density > 0]

    print(f"\n--- Activation Summary ---")
    print(f"Never active (density=0):    {n_never_active:>6d} ({n_never_active/d_sae*100:.1f}%)")
    print(f"Sometimes active (density>0):{len(active_density):>6d} ({len(active_density)/d_sae*100:.1f}%)")
    print(f"Always active (density=1):   {n_always_active:>6d} ({n_always_active/d_sae*100:.1f}%)")

    # density 구간별 분포
    thresholds = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
    print(f"\n--- Density Distribution ---")
    print(f"{'Density Range':<25s} {'Count':>8s} {'Percentage':>10s}")
    print(f"{'-'*45}")

    prev = 0.0
    for t in thresholds:
        count = ((density > prev) & (density <= t)).sum()
        pct = count / d_sae * 100
        label = f"({prev:.3f}, {t:.3f}]"
        print(f"{label:<25s} {count:>8d} {pct:>9.1f}%")
        prev = t

    # density > 0.01 feature 상세
    high_density_mask = density > 0.01
    n_high = high_density_mask.sum()
    print(f"\n--- High Density Features (density > 0.01) ---")
    print(f"Count: {n_high} ({n_high/d_sae*100:.2f}%)")

    if n_high > 0:
        high_indices = np.where(high_density_mask)[0]
        high_densities = density[high_indices]
        sorted_order = np.argsort(high_densities)[::-1]

        print(f"\nMean density:   {high_densities.mean():.4f}")
        print(f"Median density: {np.median(high_densities):.4f}")
        print(f"Max density:    {high_densities.max():.4f}")

        # 상위 30개
        n_show = min(30, len(sorted_order))
        print(f"\nTop-{n_show} highest density features:")
        print(f"{'Rank':>4s}  {'Feature#':>8s}  {'Density':>8s}  {'Active/Total':>12s}")
        for rank, idx in enumerate(sorted_order[:n_show], 1):
            feat_idx = high_indices[idx]
            d = high_densities[idx]
            n_active = int(d * n_samples)
            print(f"{rank:>4d}  #{feat_idx:>7d}  {d:>8.4f}  {n_active:>5d}/{n_samples}")

    # 전체 density 통계 (active features only)
    if len(active_density) > 0:
        print(f"\n--- Statistics (active features only) ---")
        print(f"Mean density:   {active_density.mean():.6f}")
        print(f"Median density: {np.median(active_density):.6f}")
        print(f"Std density:    {active_density.std():.6f}")
        percentiles = [25, 50, 75, 90, 95, 99]
        print(f"\nPercentiles:")
        for p in percentiles:
            val = np.percentile(active_density, p)
            print(f"  {p:>3d}th: {val:.6f}")


def main():
    parser = argparse.ArgumentParser(description="SAE Feature Density Analysis")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_4bit", action="store_true")
    args = parser.parse_args()

    # 텍스트 수집
    texts = gather_all_texts()

    # 모델 로드
    from transformers import AutoTokenizer, AutoModelForCausalLM
    print(f"\nLoading model: {args.model_name}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    if args.use_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, quantization_config=bnb_config,
            device_map='auto', torch_dtype=torch.bfloat16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name, torch_dtype=torch.bfloat16, device_map='auto'
        )
    model.eval()

    # SAE 로드
    sae, _ = load_sae(device=args.device)

    # Layer activation 추출
    print(f"\nExtracting layer {SAE_LAYER} activations for {len(texts)} texts...")
    activations = extract_layer_activations(
        model, tokenizer, texts, layer_idx=SAE_LAYER, device=args.device
    )
    print(f"Activations shape: {activations.shape}")

    # SAE encode
    print("Encoding through SAE...")
    feature_acts = compute_feature_activations(sae, activations)  # (N, D_sae)
    feature_acts_np = feature_acts.numpy()
    print(f"Feature activations shape: {feature_acts_np.shape}")

    # Density 분석
    density = analyze_density(feature_acts_np)
    print_density_report(density, n_samples=feature_acts_np.shape[0])

    # 결과 저장
    from datetime import datetime
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'outputs')
    os.makedirs(output_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(output_dir, f"feature_density_{ts}.npz")
    np.savez(save_path, density=density, n_samples=feature_acts_np.shape[0])
    print(f"\nDensity array saved to: {save_path}")


if __name__ == '__main__':
    main()
