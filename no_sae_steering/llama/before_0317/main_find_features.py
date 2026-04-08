"""
main_find_features.py
=====================
Activation Steering 벡터 추출 파이프라인

실행:
    # 모든 trait
    python main_find_features.py

    # 특정 trait만
    python main_find_features.py --trait se
"""

import argparse
import os
import json
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import MODEL_NAME, OUTPUT_DIR, TRAITS, TRAIT_NAMES, STEERING_LAYER
from feature_finder import find_steering_vector


def load_model(model_name: str, device: str = 'cuda', use_4bit: bool = False):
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


def save_results(output_dir: str, trait: str, results: dict, timestamp: str):
    os.makedirs(output_dir, exist_ok=True)

    # JSON (메타데이터 + 상위 차원 정보)
    json_data = {
        'trait':                trait,
        'trait_name':           TRAIT_NAMES[trait],
        'model':                MODEL_NAME,
        'steering_layer':       STEERING_LAYER,
        'timestamp':            timestamp,
        'n_high':               results['n_high'],
        'n_low':                results['n_low'],
        'steering_vector_norm': results['steering_vector_norm'],
        'top_dims': [
            {'dim': dim, 'diff': diff}
            for dim, diff in zip(results['top_dims'], results['top_dim_diffs'])
        ],
    }
    json_file = os.path.join(output_dir, f"act_features_{trait}_{timestamp}.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"  Saved features: {json_file}")

    # PT (steering vector)
    pt_data = {
        'trait':           trait,
        'steering_vector': results['steering_vector'],   # (4096,)
        'high_mean':       results['high_mean'],          # (4096,)
        'low_mean':        results['low_mean'],           # (4096,)
    }
    pt_file = os.path.join(output_dir, f"act_vectors_{trait}_{timestamp}.pt")
    torch.save(pt_data, pt_file)
    print(f"  Saved vectors:  {pt_file}")

    return json_file, pt_file


def main():
    parser = argparse.ArgumentParser(
        description="Activation Steering Vector Extraction Pipeline"
    )
    parser.add_argument("--model_name", type=str,  default=MODEL_NAME)
    parser.add_argument("--trait",      type=str,  default=None, choices=TRAITS)
    parser.add_argument("--device",     type=str,  default="cuda")
    parser.add_argument("--use_4bit",   action="store_true")
    parser.add_argument("--output_dir", type=str,  default=OUTPUT_DIR)
    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print("Activation Steering Vector Extraction")
    print(f"{'#'*60}")
    print(f"Model:         {args.model_name}")
    print(f"Steering layer:{STEERING_LAYER}")
    print(f"Traits:        {args.trait if args.trait else 'all'}")
    print(f"Output:        {args.output_dir}")

    model, tokenizer = load_model(args.model_name, device=args.device, use_4bit=args.use_4bit)

    traits_to_run = [args.trait] if args.trait else TRAITS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results = {}
    for trait in traits_to_run:
        print(f"\n{'#'*60}")
        print(f"Processing: {TRAIT_NAMES[trait]} ({trait.upper()})")
        print(f"{'#'*60}")

        results = find_steering_vector(
            model=model, tokenizer=tokenizer, trait=trait, device=args.device
        )

        save_results(args.output_dir, trait, results, timestamp)
        all_results[trait] = results

    print(f"\n{'#'*60}")
    print("Extraction Complete!")
    print(f"{'#'*60}")
    for trait, res in all_results.items():
        print(f"\n{TRAIT_NAMES[trait]} ({trait.upper()}):")
        print(f"  Steering vector norm: {res['steering_vector_norm']:.4f}")
        print(f"  Top dim (largest diff): #{res['top_dims'][0]}  "
              f"diff={res['top_dim_diffs'][0]:+.4f}")

    print(f"\nResults saved to: {args.output_dir}")


if __name__ == '__main__':
    main()
