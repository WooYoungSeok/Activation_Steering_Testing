"""
main_find_features.py
=====================
SAE Feature 탐색 파이프라인

Step:
1. Gemma 2B IT 모델 로드
2. Gemma Scope SAE 로드 (layer 12)
3. trait별 discriminating feature 탐색
4. feature 인덱스 + steering vector 저장

실행:
    # 모든 trait
    python main_find_features.py

    # 특정 trait만
    python main_find_features.py --trait se

    # top-K 변경
    python main_find_features.py --top_k 10
"""

import argparse
import os
import json
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import (
    MODEL_NAME, SAE_RELEASE, SAE_ID, OUTPUT_DIR,
    TRAITS, TRAIT_NAMES, TOP_K_FEATURES
)
from sae_loader import load_sae
from feature_finder import find_discriminating_features


def load_model(model_name: str, device: str = 'cuda', use_4bit: bool = False):
    """Gemma 2B IT 모델 및 토크나이저 로드"""
    print(f"\n{'='*60}")
    print(f"Loading model: {model_name}")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map='auto',
            torch_dtype=torch.bfloat16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map='auto'
        )

    model.eval()
    print(f"Model loaded: {model.config.num_hidden_layers} layers, "
          f"hidden_size={model.config.hidden_size}")
    return model, tokenizer


def save_feature_results(
    output_dir: str,
    trait: str,
    results: dict,
    timestamp: str
):
    """
    Feature 탐색 결과 저장

    - sae_features_{trait}_{timestamp}.json : 인덱스, 점수, 메타데이터
    - sae_vectors_{trait}_{timestamp}.pt    : steering 벡터 (torch)
    """
    os.makedirs(output_dir, exist_ok=True)

    # JSON (인덱스 + 점수)
    json_data = {
        'trait':       results['trait'],
        'trait_name':  TRAIT_NAMES[results['trait']],
        'sae_release': SAE_RELEASE,
        'sae_id':      SAE_ID,
        'timestamp':   timestamp,
        'top_k':       len(results['feature_indices']),
        'high_features': [
            {
                'index':        idx,
                'score':        score,
                'high_mean_act': float(results['high_mean_acts'][idx]),
                'low_mean_act':  float(results['low_mean_acts'][idx]),
            }
            for idx, score in zip(results['feature_indices'], results['feature_scores'])
        ],
        'low_features': [
            {
                'index':        idx,
                'score':        score,
                'high_mean_act': float(results['high_mean_acts'][idx]),
                'low_mean_act':  float(results['low_mean_acts'][idx]),
            }
            for idx, score in zip(results['low_feature_indices'], results['low_feature_scores'])
        ],
    }

    json_file = os.path.join(output_dir, f"sae_features_{trait}_{timestamp}.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"  Saved features: {json_file}")

    pt_data = {
        'trait':                trait,
        # High-trait features
        'feature_indices':      results['feature_indices'],
        'steering_vectors':     results['steering_vectors'],    # (K, d_model)
        'combined_vector':      results['combined_vector'],     # (d_model,)
        # Low-trait features (symmetric)
        'low_feature_indices':  results['low_feature_indices'],
        'low_steering_vectors': results['low_steering_vectors'],
        'low_combined_vector':  results['low_combined_vector'],
    }
    pt_file = os.path.join(output_dir, f"sae_vectors_{trait}_{timestamp}.pt")
    torch.save(pt_data, pt_file)
    print(f"  Saved vectors:  {pt_file}")

    return json_file, pt_file


def main():
    parser = argparse.ArgumentParser(description="SAE Feature Finding Pipeline")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)
    parser.add_argument("--trait", type=str, default=None, choices=TRAITS,
                        help="특정 trait만 처리 (default: all)")
    parser.add_argument("--top_k", type=int, default=TOP_K_FEATURES,
                        help="선택할 top-K feature 수")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print("SAE Feature Finding Pipeline")
    print(f"{'#'*60}")
    print(f"Model:    {args.model_name}")
    print(f"SAE:      {SAE_RELEASE} / {SAE_ID}")
    print(f"Top-K:    {args.top_k}")
    print(f"Traits:   {args.trait if args.trait else 'all'}")
    print(f"Output:   {args.output_dir}")

    # 모델 로드
    model, tokenizer = load_model(args.model_name, device=args.device, use_4bit=args.use_4bit)

    # SAE 로드
    sae_device = args.device if args.device != 'cpu' else 'cpu'
    sae, cfg = load_sae(device=sae_device)

    traits_to_run = [args.trait] if args.trait else TRAITS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results = {}
    for trait in traits_to_run:
        print(f"\n{'#'*60}")
        print(f"Processing: {TRAIT_NAMES[trait]} ({trait.upper()})")
        print(f"{'#'*60}")

        results = find_discriminating_features(
            model=model,
            tokenizer=tokenizer,
            sae=sae,
            trait=trait,
            top_k=args.top_k,
            device=args.device
        )

        save_feature_results(args.output_dir, trait, results, timestamp)
        all_results[trait] = results

    # 요약 출력
    print(f"\n{'#'*60}")
    print("Feature Finding Complete!")
    print(f"{'#'*60}")
    for trait, res in all_results.items():
        print(f"\n{TRAIT_NAMES[trait]} ({trait.upper()}):")
        print(f"  High features: top idx={res['feature_indices'][0]}, "
              f"top score={res['feature_scores'][0]:.4f}, "
              f"vector norm={res['combined_vector'].norm().item():.4f}")
        print(f"  Low  features: top idx={res['low_feature_indices'][0]}, "
              f"top score={res['low_feature_scores'][0]:.4f}, "
              f"vector norm={res['low_combined_vector'].norm().item():.4f}")

    print(f"\nResults saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
