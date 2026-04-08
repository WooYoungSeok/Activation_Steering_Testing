"""
main_evaluate.py
================
No-SAE Residual Stream Steering 평가 파이프라인

실행:
    # 모든 trait, coefficient sweep
    python main_evaluate.py --coeff_sweep

    # 특정 trait, 단일 coefficient
    python main_evaluate.py --trait se --coeff 10

    # baseline만 평가
    python main_evaluate.py --base_only

    # mean diff vector 사용 (전체 4096-d)
    python main_evaluate.py --trait se --coeff_sweep --use_mean_diff

    # feature 파일 직접 지정
    python main_evaluate.py --trait se --vector_file outputs/vectors_se_20260318_142941.pt
"""

import argparse
import os
import json
import glob
import torch
from datetime import datetime
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import (
    MODEL_NAME, OUTPUT_DIR, TRAITS, TRAIT_NAMES,
    DEFAULT_STEERING_COEFF, STEERING_COEFFICIENTS, STEERING_LAYER,
    MEAN_DIFF_STEERING_COEFFICIENTS, DEFAULT_MEAN_DIFF_COEFF
)
from data_loader import (
    load_item_keys, load_samples,
    get_test_items_for_trait, get_sample_description
)
from steerer import Steerer, SteeringConfig
from evaluate import (
    evaluate_trait_baseline, evaluate_trait_steered,
    evaluate_coefficient_sweep, print_evaluation_results
)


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
    pattern = os.path.join(output_dir, f"vectors_{trait}_*.pt")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: os.path.basename(f))


def load_feature_results(vector_file: str) -> dict:
    data = torch.load(vector_file, map_location='cpu', weights_only=True)
    print(f"  Loaded: {vector_file}")
    print(f"  Trait: {data['trait']}, "
          f"Layer: {data['layer']}, "
          f"Features: {len(data['feature_indices'])}, "
          f"Combined vector norm: {data['combined_vector'].norm().item():.4f}")
    if 'mean_diff_vector' in data:
        print(f"  Mean diff vector norm: {data['mean_diff_vector'].norm().item():.4f}")
    return data


def build_steering_config(
    vector_data: dict,
    coeff: float = DEFAULT_STEERING_COEFF,
    use_mean_diff: bool = False
) -> SteeringConfig:
    return SteeringConfig(
        trait=vector_data['trait'],
        feature_indices=vector_data['feature_indices'],
        combined_vector=vector_data['combined_vector'],
        mean_diff_vector=vector_data.get('mean_diff_vector'),
        coeff=coeff,
        layer=vector_data.get('layer', STEERING_LAYER),
        use_mean_diff=use_mean_diff,
    )


def main():
    parser = argparse.ArgumentParser(description="No-SAE Residual Stream Steering Evaluation Pipeline")
    parser.add_argument("--model_name",    type=str,   default=MODEL_NAME)
    parser.add_argument("--trait",         type=str,   default=None, choices=TRAITS)
    parser.add_argument("--vector_file",   type=str,   default=None)
    parser.add_argument("--coeff",         type=float, default=DEFAULT_STEERING_COEFF)
    parser.add_argument("--coeff_sweep",   action="store_true")
    parser.add_argument("--base_only",     action="store_true")
    parser.add_argument("--use_mean_diff", action="store_true",
                        help="Use full mean diff vector (4096-d) instead of top-k combined")
    parser.add_argument("--device",        type=str,   default="cuda")
    parser.add_argument("--use_4bit",      action="store_true")
    parser.add_argument("--output_dir",    type=str,   default=OUTPUT_DIR)
    args = parser.parse_args()

    vec_type = "mean_diff (full 4096-d)" if args.use_mean_diff else "combined (top-k)"

    print(f"\n{'#'*60}")
    print("No-SAE Residual Stream Steering Evaluation Pipeline")
    print(f"{'#'*60}")
    print(f"Model:       {args.model_name}")
    print(f"Traits:      {args.trait if args.trait else 'all'}")
    print(f"Coeff:       {args.coeff if not args.coeff_sweep else 'sweep'}")
    print(f"Vector type: {vec_type}")
    print(f"Mode:        {'baseline only' if args.base_only else 'steered'}")

    model, tokenizer = load_model(args.model_name, device=args.device, use_4bit=args.use_4bit)

    print(f"\n{'='*60}")
    print("Loading data")
    print(f"{'='*60}")
    items = load_item_keys()
    print(f"Loaded {len(items)} items")
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")
    for s in samples:
        print(f"  {s.case}: {get_sample_description(s)}")

    steerer = Steerer(model, tokenizer)

    traits_to_eval = [args.trait] if args.trait else TRAITS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = {}

    for trait in traits_to_eval:
        test_indices = [idx for idx, stmt in items.items() if stmt.trait == trait]
        print(f"  {TRAIT_NAMES[trait]}: using all {len(test_indices)} items from xlsx")
        trait_name = TRAIT_NAMES[trait]

        print(f"\n{'#'*60}")
        print(f"Evaluating: {trait_name} ({trait.upper()})")
        print(f"{'#'*60}")

        # Baseline
        print("\nBaseline evaluation...")
        baseline = evaluate_trait_baseline(
            steerer=steerer, items=items,
            samples=samples, test_indices=test_indices, trait=trait
        )
        print(f"  Baseline accuracy: {baseline['accuracy']:.4f} "
              f"(mean logit_diff: {baseline['mean_logit_diff']:+.4f})")

        if args.base_only:
            all_results[trait] = {'baseline': baseline}
            continue

        # Feature 파일 로드
        vf = args.vector_file
        if vf is None:
            vf = find_latest_vector_file(args.output_dir, trait)
        if vf is None or not os.path.exists(vf):
            print(f"  WARNING: No vector file found for '{trait}'. "
                  f"Run main_find_features.py first.")
            all_results[trait] = {'baseline': baseline, 'steered': None}
            continue

        vector_data = load_feature_results(vf)
        config = build_steering_config(
            vector_data, coeff=args.coeff, use_mean_diff=args.use_mean_diff
        )

        # Steering 평가
        if args.coeff_sweep:
            # use_mean_diff면 작은 coeff 범위 사용
            coeffs = MEAN_DIFF_STEERING_COEFFICIENTS if args.use_mean_diff \
                     else STEERING_COEFFICIENTS
            sweep_result = evaluate_coefficient_sweep(
                steerer=steerer, config=config, items=items,
                samples=samples, test_indices=test_indices, trait=trait,
                coefficients=coeffs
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
            'baseline':       baseline,
            'steered':        steered,
            'vector_file':    vf,
            'use_mean_diff':  args.use_mean_diff,
        }

    # 결과 저장
    os.makedirs(args.output_dir, exist_ok=True)
    suffix = "_meandiff" if args.use_mean_diff else ""
    results_file = os.path.join(args.output_dir, f"evaluation{suffix}_{timestamp}.json")

    def to_serializable(obj):
        if isinstance(obj, torch.Tensor):
            return obj.tolist()
        if isinstance(obj, dict):
            return {str(k): to_serializable(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [to_serializable(v) for v in obj]
        return obj

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(to_serializable(all_results), f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to: {results_file}")

    print(f"\n{'#'*60}")
    print("Evaluation Complete!")
    print(f"{'#'*60}")
    for trait, res in all_results.items():
        base_acc = res.get('baseline', {}).get('accuracy', 0.0)
        steered  = res.get('steered')
        if steered:
            steer_acc   = steered.get('overall_accuracy', 0.0)
            improvement = steered.get('overall_improvement', 0.0)
            print(f"\n{TRAIT_NAMES[trait]} ({trait.upper()}):")
            print(f"  Baseline: {base_acc:.4f}")
            print(f"  Steered:  {steer_acc:.4f} ({improvement:+.4f})")
        else:
            print(f"\n{TRAIT_NAMES[trait]}: baseline={base_acc:.4f} (no steering)")


if __name__ == '__main__':
    main()
