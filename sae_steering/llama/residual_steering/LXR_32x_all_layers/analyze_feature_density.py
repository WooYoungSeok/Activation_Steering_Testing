"""
analyze_feature_density.py
==========================
SAE feature density 분석 (전 layer attention output)

각 layer의 attention SAE에 대해 density를 계산하고
layer별 .npz 파일로 저장.

실행:
    python analyze_feature_density.py
    python analyze_feature_density.py --device cuda --use_4bit
    python analyze_feature_density.py --layers 10 11 12 13 14 15 16 17 18 19 20
"""

import argparse
import os
import torch
import numpy as np
import pandas as pd

from config import (
    MODEL_NAME, SAE_LAYERS, SAE_D_SAE,
    TRAIT_DESCRIPTIONS, TRAITS, TRAIT_NAMES,
    DENSITY_DIR
)
from sae_loader import load_sae, unload_sae
from feature_finder import extract_all_layers_activations_v2, compute_feature_activations
from data_loader import load_item_keys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MATH_DATASET_PATH = os.path.join(SCRIPT_DIR, 'math_dataset', 'gsm8k_add_task.parquet')


def gather_all_texts():
    """분석에 사용할 텍스트를 모두 수집"""
    texts = []

    # 1) Trait 설명 문장
    for trait in TRAITS:
        for level in ['high', 'low']:
            texts.extend(TRAIT_DESCRIPTIONS[(trait, level)])
    print(f"  Trait descriptions: {len(texts)}")

    # 2) 설문 문항
    items = load_item_keys()
    for item in items.values():
        texts.append(item.text)
    print(f"  + Survey items: {len(items)}")

    # 3) 수학 문제
    if os.path.exists(MATH_DATASET_PATH):
        df = pd.read_parquet(MATH_DATASET_PATH)
        df = df[df['cleaning_status'] != 'rejected']
        math_prompts = df['platinum_prompt'].tolist()
        texts.extend(math_prompts)
        print(f"  + Math prompts (gsm8k): {len(math_prompts)}")
    else:
        print(f"  WARNING: {MATH_DATASET_PATH} not found, skipping math prompts")

    texts = list(dict.fromkeys(texts))
    print(f"Total unique texts for density analysis: {len(texts)}")
    return texts


def analyze_density(feature_acts: np.ndarray):
    n_samples = feature_acts.shape[0]
    active_mask = feature_acts > 0
    density = active_mask.mean(axis=0)
    return density


def main():
    parser = argparse.ArgumentParser(description="SAE Feature Density Analysis (all layers)")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--layers", type=int, nargs='+', default=None,
                        help="분석할 layer 목록 (기본: 전체 0~31)")
    args = parser.parse_args()

    layers = args.layers if args.layers else SAE_LAYERS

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

    # 전 layer activation 한 번에 추출
    print(f"\nExtracting attention output activations from {len(layers)} layers for {len(texts)} texts...")
    acts_by_layer = extract_all_layers_activations_v2(
        model, tokenizer, texts, layers, device=args.device
    )

    # 결과 저장 디렉토리
    os.makedirs(DENSITY_DIR, exist_ok=True)

    # layer별 SAE encode + density 계산
    for layer_idx in layers:
        if layer_idx not in acts_by_layer:
            print(f"  Layer {layer_idx}: no activations, skipping")
            continue

        activations = acts_by_layer[layer_idx]
        print(f"\n{'='*50}")
        print(f"Layer {layer_idx}: activations shape {tuple(activations.shape)}")

        sae, _ = load_sae(layer_idx, device=args.device, use_cache=False)

        feature_acts = compute_feature_activations(sae, activations)
        feature_acts_np = feature_acts.numpy()

        density = analyze_density(feature_acts_np)

        n_active = (density > 0).sum()
        n_high = (density > MAX_FEATURE_DENSITY).sum()
        print(f"  Active features: {n_active}/{SAE_D_SAE} ({n_active/SAE_D_SAE*100:.1f}%)")
        print(f"  High density (>{MAX_FEATURE_DENSITY}): {n_high}")

        save_path = os.path.join(DENSITY_DIR, f'feature_density_l{layer_idx}.npz')
        np.savez(save_path, density=density, n_samples=feature_acts_np.shape[0])
        print(f"  Saved: {save_path}")

        del sae
        torch.cuda.empty_cache()

    print(f"\nDensity analysis complete for {len(layers)} layers.")
    print(f"Files saved to: {DENSITY_DIR}")


# config에서 MAX_FEATURE_DENSITY import (print용)
from config import MAX_FEATURE_DENSITY

if __name__ == '__main__':
    main()
