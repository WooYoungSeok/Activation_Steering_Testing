"""
main_evaluate_for_se_OOD.py
===========================
SE(Self-Efficacy) OOD 평가 파이프라인
- for_se_OOD.xlsx에서 test item 로드
- SE trait만 지원 (다른 trait 지정 시 오류)

실행:
    python main_evaluate_for_se_OOD.py --coeff_sweep
    python main_evaluate_for_se_OOD.py --coeff 20
    python main_evaluate_for_se_OOD.py --base_only
"""

import argparse
import os
import json
import glob
import sys
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import (
    MODEL_NAME, OUTPUT_DIR, TRAIT_NAMES,
    DEFAULT_STEERING_COEFF, STEERING_COEFFICIENTS, SAE_LAYER
)
from data_loader import (
    load_item_keys, load_samples, get_sample_description
)
from sae_steerer import SAESteerer, SAESteeringConfig
from evaluate import (
    evaluate_trait_baseline, evaluate_trait_steered,
    evaluate_coefficient_sweep, print_evaluation_results
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
SE_OOD_FILE = os.path.join(SCRIPT_DIR, 'for_se_OOD.xlsx')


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


def find_latest_vector_file(output_dir: str, trait: str) -> str:
    pattern = os.path.join(output_dir, f"sae_vectors_{trait}_*.pt")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: os.path.basename(f))


def load_feature_results(vector_file: str) -> dict:
    data = torch.load(vector_file, map_location='cpu', weights_only=True)
    print(f"  Loaded: {vector_file}")
    print(f"  Trait: {data['trait']}, "
          f"Features: {len(data['feature_indices'])}, "
          f"Vector norm: {data['combined_vector'].norm().item():.4f}")
    return data


def build_steering_config(vector_data: dict, coeff: float = DEFAULT_STEERING_COEFF) -> SAESteeringConfig:
    return SAESteeringConfig(
        trait=vector_data['trait'],
        feature_indices=vector_data['feature_indices'],
        combined_vector=vector_data['combined_vector'],
        coeff=coeff,
        layer=SAE_LAYER
    )


def main():
    parser = argparse.ArgumentParser(description="SE OOD Evaluation (for_se_OOD.xlsx)")
    parser.add_argument("--model_name",  type=str,   default=MODEL_NAME)
    parser.add_argument("--trait",       type=str,   default='se')
    parser.add_argument("--vector_file", type=str,   default=None)
    parser.add_argument("--coeff",       type=float, default=DEFAULT_STEERING_COEFF)
    parser.add_argument("--coeff_sweep", action="store_true")
    parser.add_argument("--base_only",   action="store_true")
    parser.add_argument("--device",      type=str,   default="cuda")
    parser.add_argument("--use_4bit",    action="store_true")
    parser.add_argument("--output_dir",  type=str,   default=OUTPUT_DIR)
    args = parser.parse_args()

    # SE만 허용
    if args.trait != 'se':
        print(f"ERROR: This script only supports --trait se. Got: '{args.trait}'")
        sys.exit(1)

    trait = 'se'

    print(f"\n{'#'*60}")
    print("SE OOD Evaluation (for_se_OOD.xlsx)")
    print(f"{'#'*60}")
    print(f"Model:  {args.model_name}")
    print(f"Trait:  {TRAIT_NAMES[trait]} (OOD)")
    print(f"Coeff:  {args.coeff if not args.coeff_sweep else 'sweep'}")
    print(f"Mode:   {'baseline only' if args.base_only else 'steered'}")
    print(f"Data:   {SE_OOD_FILE}")

    model, tokenizer = load_model(args.model_name, device=args.device, use_4bit=args.use_4bit)

    # OOD item 로드
    print(f"\n{'='*60}")
    print("Loading OOD data")
    print(f"{'='*60}")
    items = load_item_keys(filepath=SE_OOD_FILE)
    print(f"Loaded {len(items)} OOD items from for_se_OOD.xlsx")

    # 모든 item ID를 test index로 사용
    test_indices = list(items.keys())
    print(f"Test indices (all): {test_indices}")

    # Sample 로드 (기존 Test-set.json 사용)
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")
    for s in samples:
        print(f"  {s.case}: {get_sample_description(s)}")

    steerer = SAESteerer(model, tokenizer)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    print(f"\n{'#'*60}")
    print(f"Evaluating: {TRAIT_NAMES[trait]} ({trait.upper()}) - OOD")
    print(f"{'#'*60}")

    # Baseline
    print("\nBaseline evaluation...")
    baseline = evaluate_trait_baseline(
        steerer=steerer, items=items,
        samples=samples, test_indices=test_indices, trait=trait
    )
    print(f"  Baseline accuracy: {baseline['accuracy']:.4f} "
          f"(mean logit_diff: {baseline['mean_logit_diff']:+.4f})")

    all_results = {}

    if args.base_only:
        all_results[trait] = {'baseline': baseline}
    else:
        # Feature 파일 로드
        vf = args.vector_file
        if vf is None:
            vf = find_latest_vector_file(args.output_dir, trait)
        if vf is None or not os.path.exists(vf):
            print(f"  ERROR: No vector file found for '{trait}'. "
                  f"Run main_find_features.py first.")
            sys.exit(1)

        vector_data = load_feature_results(vf)
        config = build_steering_config(vector_data, coeff=args.coeff)

        # Steering 평가
        if args.coeff_sweep:
            sweep_result = evaluate_coefficient_sweep(
                steerer=steerer, config=config, items=items,
                samples=samples, test_indices=test_indices, trait=trait
            )
            best_coeff = sweep_result['best_coeff']
            steered = sweep_result['results_by_coeff'][best_coeff]
            steered['sweep'] = {
                c: {
                    'overall_accuracy':    r['overall_accuracy'],
                    'overall_improvement': r['overall_improvement']
                }
                for c, r in sweep_result['results_by_coeff'].items()
            }
        else:
            steered = evaluate_trait_steered(
                steerer=steerer, config=config, items=items,
                samples=samples, test_indices=test_indices,
                trait=trait, coeff=args.coeff
            )

        print_evaluation_results(steered, verbose=True)
        all_results[trait] = {
            'baseline':    baseline,
            'steered':     steered,
            'vector_file': vf,
        }

    # 결과 저장
    os.makedirs(args.output_dir, exist_ok=True)
    results_file = os.path.join(args.output_dir, f"evaluation_sae_se_OOD_{timestamp}.json")

    def to_serializable(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, dict):
            return {k: to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        return obj

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(to_serializable(all_results), f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {results_file}")

    print(f"\n{'#'*60}")
    print("SE OOD Evaluation Complete!")
    print(f"{'#'*60}")
    base_acc = all_results[trait].get('baseline', {}).get('accuracy', 0.0)
    steered_res = all_results[trait].get('steered')
    if steered_res:
        steer_acc   = steered_res.get('overall_accuracy', 0.0)
        improvement = steered_res.get('overall_improvement', 0.0)
        print(f"\n{TRAIT_NAMES[trait]} (OOD):")
        print(f"  Baseline: {base_acc:.4f}")
        print(f"  Steered:  {steer_acc:.4f} ({improvement:+.4f})")
    else:
        print(f"\n{TRAIT_NAMES[trait]} (OOD): baseline={base_acc:.4f} (no steering)")


if __name__ == '__main__':
    main()
