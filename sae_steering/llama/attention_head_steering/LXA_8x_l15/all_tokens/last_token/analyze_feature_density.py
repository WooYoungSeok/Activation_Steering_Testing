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

import json

from config import (
    MODEL_NAME, SAE_LAYERS, SAE_D_SAE,
    DENSITY_DIR
)
from sae_loader import load_sae, unload_sae
from feature_finder import (
    extract_layer_activations, extract_layer_activations_from_qa,
    compute_feature_activations
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MATH_DATASET_PATH = os.path.join(SCRIPT_DIR, 'math_dataset', 'gsm8k_add_task.parquet')

QA_JSON_FILES = [
    os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_high_1.json'),
    os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_high_2.json'),
    os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_high_3.json'),
    os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_low_1.json'),
    os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_low_2.json'),
    os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_low_3.json'),
]


def gather_qa_pairs():
    """QA JSON 파일에서 (question_form, response) 쌍 수집"""
    pairs = []
    for path in QA_JSON_FILES:
        if not os.path.exists(path):
            print(f"  WARNING: {path} not found")
            continue
        with open(path, 'r', encoding='utf-8') as f:
            items = json.load(f)
        for item in items:
            q = item.get('question_form', '').strip()
            r = item.get('response', '').strip()
            if q and r:
                pairs.append((q, r))
    print(f"  QA pairs: {len(pairs)}")
    return pairs


def gather_math_prompts():
    """gsm8k math prompts 수집"""
    if not os.path.exists(MATH_DATASET_PATH):
        print(f"  WARNING: {MATH_DATASET_PATH} not found")
        return []
    df = pd.read_parquet(MATH_DATASET_PATH)
    df = df[df['cleaning_status'] != 'rejected']
    prompts = df['platinum_prompt'].tolist()
    print(f"  Math prompts (gsm8k): {len(prompts)}")
    return prompts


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

    qa_pairs = gather_qa_pairs()
    math_prompts = gather_math_prompts()
    print(f"Total inputs: {len(qa_pairs)} QA pairs + {len(math_prompts)} math prompts")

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

    # 결과 저장 디렉토리
    os.makedirs(DENSITY_DIR, exist_ok=True)

    # layer별 activation 추출 + SAE encode + density 계산
    for layer_idx in layers:
        print(f"\nExtracting activations for layer {layer_idx}...")
        acts_qa = extract_layer_activations_from_qa(
            model, tokenizer, qa_pairs, layer_idx=layer_idx, device=args.device
        )
        acts_math = extract_layer_activations(
            model, tokenizer, math_prompts, layer_idx=layer_idx, device=args.device
        )
        activations = torch.cat([acts_qa, acts_math], dim=0)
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
