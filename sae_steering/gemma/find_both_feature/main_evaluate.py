"""
main_evaluate.py
================
SAE Steering 평가 파이프라인

Step:
1. Gemma 2B IT 로드
2. 설문 데이터 로드 (items, samples, trait_indices)
3. outputs/에서 feature 파일 로드 (sae_features_*.json + sae_vectors_*.pt)
4. SAESteerer 생성
5. trait별 평가 (baseline + steered)
6. 결과 저장

실행:
    # 모든 trait, coefficient sweep
    python main_evaluate.py --coeff_sweep

    # 특정 trait, 단일 coefficient
    python main_evaluate.py --trait se --coeff 100

    # baseline만 평가
    python main_evaluate.py --base_only

    # feature 파일 직접 지정
    python main_evaluate.py --trait se --vector_file outputs/sae_vectors_se_20250304_120000.pt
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
    DEFAULT_STEERING_COEFF, STEERING_COEFFICIENTS
)
from data_loader import (
    load_item_keys, load_samples, get_trait_indices,
    get_test_items_for_trait, get_sample_description
)
from sae_steerer import SAESteerer, SAESteeringConfig
from evaluate import (
    evaluate_trait_baseline, evaluate_trait_steered,
    evaluate_coefficient_sweep, print_evaluation_results
)


def load_model(model_name: str, device: str = 'cuda', use_4bit: bool = False):
    """Gemma 2B IT 로드"""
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
    """outputs/에서 trait에 해당하는 가장 최신 타임스탬프 vector 파일 탐색
    파일명의 타임스탬프(YYYYMMDD_HHMMSS)로 정렬 (mtime은 복사 시 변경되므로 사용 안 함)"""
    pattern = os.path.join(output_dir, f"sae_vectors_{trait}_*.pt")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: os.path.basename(f))


def load_feature_results(vector_file: str) -> dict:
    """
    sae_vectors_{trait}_{timestamp}.pt 로드

    Returns:
        {trait, feature_indices, steering_vectors, combined_vector,
         low_feature_indices, low_steering_vectors, low_combined_vector}
    """
    data = torch.load(vector_file, map_location='cpu', weights_only=True)
    print(f"  Loaded: {vector_file}")
    print(f"  Trait: {data['trait']}, "
          f"High features: {len(data['feature_indices'])} (norm={data['combined_vector'].norm().item():.4f}), "
          f"Low features: {len(data['low_feature_indices'])} (norm={data['low_combined_vector'].norm().item():.4f})")
    return data


def build_steering_config(
    vector_data: dict,
    coeff: float = DEFAULT_STEERING_COEFF
) -> SAESteeringConfig:
    """vector 파일 데이터로 SAESteeringConfig 생성"""
    from config import SAE_LAYER
    return SAESteeringConfig(
        trait=vector_data['trait'],
        feature_indices=vector_data['feature_indices'],
        combined_vector=vector_data['combined_vector'],
        low_feature_indices=vector_data['low_feature_indices'],
        low_combined_vector=vector_data['low_combined_vector'],
        coeff=coeff,
        layer=SAE_LAYER
    )


def main():
    parser = argparse.ArgumentParser(description="SAE Steering Evaluation Pipeline")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)
    parser.add_argument("--trait", type=str, default=None, choices=TRAITS,
                        help="특정 trait만 평가 (default: all)")
    parser.add_argument("--vector_file", type=str, default=None,
                        help="sae_vectors_{trait}.pt 파일 경로 (없으면 최신 파일 자동 탐색)")
    parser.add_argument("--coeff", type=float, default=DEFAULT_STEERING_COEFF,
                        help="Steering coefficient (단일 실행 시)")
    parser.add_argument("--coeff_sweep", action="store_true",
                        help="Coefficient sweep 실행 (STEERING_COEFFICIENTS 전체)")
    parser.add_argument("--base_only", action="store_true",
                        help="Baseline만 평가 (steering 없이)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print("SAE Steering Evaluation Pipeline")
    print(f"{'#'*60}")
    print(f"Model:  {args.model_name}")
    print(f"Traits: {args.trait if args.trait else 'all'}")
    print(f"Coeff:  {args.coeff if not args.coeff_sweep else 'sweep'}")
    print(f"Mode:   {'baseline only' if args.base_only else 'steered'}")

    # 모델 로드
    model, tokenizer = load_model(args.model_name, device=args.device, use_4bit=args.use_4bit)

    # 데이터 로드
    print(f"\n{'='*60}")
    print("Loading data")
    print(f"{'='*60}")
    items = load_item_keys()
    print(f"Loaded {len(items)} items")
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")
    for s in samples:
        print(f"  {s.case}: {get_sample_description(s)}")
    trait_indices = get_trait_indices()
    for t, idx in trait_indices.items():
        print(f"  {TRAIT_NAMES[t]}: {len(idx['train'])} train, {len(idx['test'])} test")

    # SAESteerer 생성
    steerer = SAESteerer(model, tokenizer)

    traits_to_eval = [args.trait] if args.trait else TRAITS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = {}

    for trait in traits_to_eval:
        test_indices = trait_indices[trait]['test']
        trait_name   = TRAIT_NAMES[trait]

        print(f"\n{'#'*60}")
        print(f"Evaluating: {trait_name} ({trait.upper()})")
        print(f"{'#'*60}")

        # --- Baseline ---
        print("\nBaseline evaluation...")
        baseline = evaluate_trait_baseline(
            steerer=steerer,
            items=items,
            samples=samples,
            test_indices=test_indices,
            trait=trait
        )
        print(f"  Baseline accuracy: {baseline['accuracy']:.4f} "
              f"(mean logit_diff: {baseline['mean_logit_diff']:+.4f})")

        if args.base_only:
            all_results[trait] = {'baseline': baseline}
            continue

        # --- Feature 파일 로드 ---
        vf = args.vector_file
        if vf is None:
            vf = find_latest_vector_file(args.output_dir, trait)
        if vf is None or not os.path.exists(vf):
            print(f"  WARNING: No vector file found for '{trait}'. "
                  f"Run main_find_features.py first.")
            all_results[trait] = {'baseline': baseline, 'steered': None}
            continue

        vector_data = load_feature_results(vf)
        config = build_steering_config(vector_data, coeff=args.coeff)

        # --- Steering 평가 ---
        if args.coeff_sweep:
            sweep_result = evaluate_coefficient_sweep(
                steerer=steerer,
                config=config,
                items=items,
                samples=samples,
                test_indices=test_indices,
                trait=trait
            )
            best_coeff = sweep_result['best_coeff']
            steered = sweep_result['results_by_coeff'][best_coeff]
            steered['sweep'] = {
                c: {
                    'overall_accuracy': r['overall_accuracy'],
                    'overall_improvement': r['overall_improvement']
                }
                for c, r in sweep_result['results_by_coeff'].items()
            }
        else:
            steered = evaluate_trait_steered(
                steerer=steerer,
                config=config,
                items=items,
                samples=samples,
                test_indices=test_indices,
                trait=trait,
                coeff=args.coeff
            )

        print_evaluation_results(steered, verbose=True)
        all_results[trait] = {
            'baseline': baseline,
            'steered':  steered,
            'vector_file': vf,
        }

    # 결과 저장
    os.makedirs(args.output_dir, exist_ok=True)
    results_file = os.path.join(args.output_dir, f"evaluation_sae_{timestamp}.json")

    # torch.Tensor는 JSON 직렬화 불가 → float 변환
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

    # 최종 요약
    print(f"\n{'#'*60}")
    print("Evaluation Complete!")
    print(f"{'#'*60}")
    for trait, res in all_results.items():
        base_acc = res.get('baseline', {}).get('accuracy', 0.0)
        steered  = res.get('steered')
        if steered:
            steer_acc = steered.get('overall_accuracy', 0.0)
            improvement = steered.get('overall_improvement', 0.0)
            print(f"\n{TRAIT_NAMES[trait]} ({trait.upper()}):")
            print(f"  Baseline: {base_acc:.4f}")
            print(f"  Steered:  {steer_acc:.4f} ({improvement:+.4f})")
        else:
            print(f"\n{TRAIT_NAMES[trait]}: baseline={base_acc:.4f} (no steering)")


if __name__ == '__main__':
    main()
