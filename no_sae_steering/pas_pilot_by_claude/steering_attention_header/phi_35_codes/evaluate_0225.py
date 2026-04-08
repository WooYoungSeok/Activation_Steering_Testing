"""
evaluate.py
===========
Base 모델과 Steered 모델의 test set 정답률 비교

실행:
    # 특정 trait 평가 (intervention 파일 필요)
    python evaluate.py --trait se --intervention_file outputs/interventions_se_*.pkl

    # 모든 trait 평가
    python evaluate.py --evaluate_all

    # Alpha 값 조정
    python evaluate.py --trait im --alpha 2.0
"""

import argparse
import os
import json
import pickle
import numpy as np
import torch
from glob import glob
from datetime import datetime
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import (
    OUTPUT_DIR, TRAITS, TRAIT_NAMES, DEFAULT_MODEL, DEFAULT_ALPHA, SYSTEM_PROMPTS
)
from data_utils_0225 import (
    load_item_keys, load_samples, get_trait_indices,
    format_evaluation_prompt, get_sample_description
)
from steering import ActivationSteering


def load_model(model_name: str, use_4bit: bool = False):
    """모델 및 토크나이저 로드"""
    print(f"Loading model: {model_name}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = 'left'

    if use_4bit:
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=quantization_config,
            device_map='auto',
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map='auto',
            trust_remote_code=True
        )

    model.eval()
    return model, tokenizer


def get_model_response(
    model,
    tokenizer,
    prompt: str,
    model_name: str,
    debug: bool = False,
) -> str:
    """
    모델의 1/-1 응답 추출

    prompt는 "Answer:" pre-fill까지 포함된 상태.
    모델은 "Answer:" 바로 뒤에 " 1" 또는 " -1"만 생성.
    max_new_tokens=3으로 충분 (토큰 수: "-1" = 2토큰, "1" = 1토큰).
    """
    device = next(model.parameters()).device

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    input_ids = input_ids.to(device)

    with torch.no_grad():
        outputs = model.generate(
            input_ids,
            max_new_tokens=3,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    generated_tokens = outputs[0][input_ids.shape[1]:]
    raw_response = tokenizer.decode(generated_tokens, skip_special_tokens=True).strip()

    if debug:
        print(f"    [RAW OUTPUT] '{raw_response}'")

    # 첫 토큰 기준으로 -1 / 1 판별
    # -1을 먼저 체크 (1이 -1 안에 포함되므로)
    first_token = raw_response.strip().split()[0].rstrip(".,!?") if raw_response.strip() else ""
    if first_token == "-1":
        return "-1"
    if first_token == "1":
        return "1"
    return "Unknown"


def evaluate_sample_accuracy(
    model,
    tokenizer,
    model_name: str,
    items: dict,
    sample,
    test_indices: list,
    trait: str,
    system_prompt: str = "",
    debug: bool = False,
    debug_n: int = 3,
) -> dict:
    """
    특정 샘플에 대해 test items의 정답률 계산

    Args:
        debug: True면 모든 문항의 raw 모델 출력을 출력
        debug_n: debug=False일 때 첫 N개 문항만 raw 출력 (sanity check용)

    Returns:
        {'correct': int, 'total': int, 'accuracy': float, 'details': [...]}
    """
    correct = 0
    total = 0
    details = []
    unknown_count = 0

    for item_id in test_indices:
        if item_id not in items:
            continue

        statement = items[item_id]
        if statement.trait != trait:
            continue

        # 응답값 확인
        response = sample.responses.get(item_id, 0)
        if response == 0:
            continue

        # 기대 응답 계산
        is_accurate = (response == 2)
        is_positive_keyed = (statement.key == 1)

        # label=1이면 동의(1)가 정답, label=0이면 비동의(-1)가 정답
        expected_label = 1 if (is_accurate == is_positive_keyed) else 0
        expected_response = "1" if expected_label == 1 else "-1"

        # 모델 응답 획득
        # chat template 적용 후 "Answer:" pre-fill 추가:
        # assistant turn 직후에 "Answer:"를 붙여 모델이 Yes/No만 이어 생성하도록 강제
        question = format_evaluation_prompt(statement.text)
        # apply_chat_template 통일 — LLaMA-3/Phi-3.5 모두 지원
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": question}
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        prompt += "Answer:"  # assistant turn 직후 pre-fill

        # sanity check: 첫 debug_n개 또는 debug 모드면 raw 출력 표시
        verbose = debug or (total < debug_n)
        if verbose:
            print(f"  [item {item_id}] key={'+'if statement.key==1 else '-'}{trait} "
                  f"| expected={expected_response} | stmt='{statement.text[:40]}...'")
            print(f"    [FULL PROMPT]\n{'-'*40}")
            print(prompt)
            print(f"{'-'*40}")

        actual_response = get_model_response(
            model, tokenizer, prompt, model_name, debug=verbose
        )

        if verbose:
            match = "✓" if actual_response == expected_response else "✗"
            print(f"    → parsed='{actual_response}' {match}")

        if actual_response == 'Unknown':
            unknown_count += 1

        is_correct = (actual_response == expected_response)
        if is_correct:
            correct += 1
        total += 1

        details.append({
            'item_id': item_id,
            'statement': statement.text[:50] + '...',
            'key': statement.key,
            'expected': expected_response,
            'actual': actual_response,
            'correct': is_correct
        })

    accuracy = correct / total if total > 0 else 0.0

    if unknown_count > 0:
        print(f"  ⚠ Unknown responses: {unknown_count}/{total} "
              f"({unknown_count/total*100:.1f}%) — 파싱 실패 (Yes/No/agree/disagree 없음)")

    return {
        'correct': correct,
        'total': total,
        'accuracy': accuracy,
        'unknown_count': unknown_count,
        'details': details
    }


def evaluate_trait(
    model,
    tokenizer,
    model_name: str,
    items: dict,
    samples: list,
    trait_indices: dict,
    trait: str,
    interventions: dict = None,
    alpha: float = DEFAULT_ALPHA,
    steering: ActivationSteering = None,
    debug: bool = False,
) -> dict:
    """
    특정 trait에 대해 모든 샘플의 정답률 평가

    Returns:
        {
            'trait': str,
            'base_accuracy': float,
            'steered_accuracy': float (if interventions provided),
            'sample_results': [...]
        }
    """
    test_indices = trait_indices[trait]['test']
    print(f"\nEvaluating {TRAIT_NAMES[trait]} ({trait.upper()})")
    print(f"  Test items: {len(test_indices)}")

    sample_results = []

    for sample in tqdm(samples, desc=f"Evaluating {trait}"):
        sample_desc = get_sample_description(sample)
        trait_level = sample.get_trait_level(trait)

        # 샘플의 personality system prompt 생성 (해당 trait만, config.SYSTEM_PROMPTS 직접 사용)
        sample_sys_prompt = SYSTEM_PROMPTS.get((trait, trait_level), "You are a helpful assistant.")

        result = {
            'case': sample.case,
            'description': sample_desc,
            f'{trait}_level': trait_level,
        }

        # Base 모델 평가
        if steering:
            steering.reset()

        if debug:
            print(f"\n--- Sample: {sample.case} ({trait_level}) ---")

        base_result = evaluate_sample_accuracy(
            model, tokenizer, model_name,
            items, sample, test_indices, trait,
            system_prompt=sample_sys_prompt,
            debug=debug,
        )
        result['base_accuracy'] = base_result['accuracy']
        result['base_correct'] = base_result['correct']
        result['base_total'] = base_result['total']
        result['base_unknown'] = base_result['unknown_count']

        # Steered 모델 평가
        if interventions and steering:
            # interventions는 'high trait' 방향이라고 가정
            mag = abs(alpha)
            signed_alpha = mag if trait_level == "high" else -mag

            steering.apply_steering(interventions, alpha=signed_alpha)

            steered_result = evaluate_sample_accuracy(
                model, tokenizer, model_name,
                items, sample, test_indices, trait,
                system_prompt=sample_sys_prompt,
                debug=debug,
            )
            result['steered_accuracy'] = steered_result['accuracy']
            result['steered_correct'] = steered_result['correct']
            result['steered_unknown'] = steered_result['unknown_count']

            steering.reset()

        sample_results.append(result)

    # 전체 통계 계산
    base_total_correct = sum(r['base_correct'] for r in sample_results)
    base_total_items = sum(r['base_total'] for r in sample_results)
    base_total_unknown = sum(r.get('base_unknown', 0) for r in sample_results)
    base_overall_acc = base_total_correct / base_total_items if base_total_items > 0 else 0

    summary = {
        'trait': trait,
        'trait_name': TRAIT_NAMES[trait],
        'alpha': alpha if interventions else None,
        'base_overall_accuracy': base_overall_acc,
        'base_unknown_ratio': base_total_unknown / base_total_items if base_total_items > 0 else 0,
        'sample_results': sample_results
    }

    if interventions:
        steered_total_correct = sum(r.get('steered_correct', 0) for r in sample_results)
        steered_overall_acc = steered_total_correct / base_total_items if base_total_items > 0 else 0
        summary['steered_overall_accuracy'] = steered_overall_acc
        summary['improvement'] = steered_overall_acc - base_overall_acc

    return summary


def print_evaluation_results(results: dict):
    """평가 결과 출력"""
    trait = results['trait']
    print(f"\n{'='*70}")
    print(f"{results['trait_name']} ({trait.upper()}) Evaluation Results")
    print(f"{'='*70}")

    if results.get('alpha'):
        print(f"Alpha: {results['alpha']}")

    unknown_ratio = results.get('base_unknown_ratio', 0)
    if unknown_ratio > 0.1:
        print(f"⚠  Unknown (파싱 실패) 비율: {unknown_ratio*100:.1f}% — "
              f"응답 패턴 확인 필요 (--debug 플래그 사용)")

    print(f"\nOverall Accuracy:")
    print(f"  Base model: {results['base_overall_accuracy']*100:.1f}%")

    if 'steered_overall_accuracy' in results:
        print(f"  Steered model: {results['steered_overall_accuracy']*100:.1f}%")
        print(f"  Improvement: {results['improvement']*100:+.1f}%")

    print(f"\nPer-Sample Results (by {trait.upper()} level):")
    print("-" * 70)
    print(f"{'Case':<25} {trait.upper():>8} {'Base':>10} {'Steered':>10} {'Diff':>8} {'Unknown':>8}")
    print("-" * 70)

    for level in ('high', 'low'):
        for r in results['sample_results']:
            if r[f'{trait}_level'] != level:
                continue
            base_acc    = f"{r['base_accuracy']*100:.1f}%"
            steered_acc = (f"{r.get('steered_accuracy', 0)*100:.1f}%"
                           if 'steered_accuracy' in r else 'N/A')
            diff = (r.get('steered_accuracy', 0) - r['base_accuracy']
                    if 'steered_accuracy' in r else 0)
            diff_str = f"{diff*100:+.1f}%" if 'steered_accuracy' in r else ''
            unknown  = r.get('base_unknown', 0)
            total    = r.get('base_total', 1)
            unk_str  = f"{unknown}/{total}"
            print(f"{r['case']:<25} {level.upper():>8} {base_acc:>10} "
                  f"{steered_acc:>10} {diff_str:>8} {unk_str:>8}")

    print("-" * 70)


def find_latest_intervention(output_dir: str, trait: str) -> str:
    """최신 intervention 파일 찾기"""
    pattern = os.path.join(output_dir, f"interventions_{trait}_*.pkl")
    files = sorted(glob(pattern))
    return files[-1] if files else None


def main():
    parser = argparse.ArgumentParser(description="Evaluate Base vs Steered Model")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL,
                        help="HuggingFace model name")
    parser.add_argument("--trait", type=str, default=None, choices=TRAITS,
                        help="Trait to evaluate")
    parser.add_argument("--intervention_file", type=str, default=None,
                        help="Path to intervention pickle file")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA,
                        help="Intervention strength")
    parser.add_argument("--use_4bit", action="store_true",
                        help="Use 4-bit quantization")
    parser.add_argument("--evaluate_all", action="store_true",
                        help="Evaluate all traits")
    parser.add_argument("--base_only", action="store_true",
                        help="Only evaluate base model (no steering)")
    parser.add_argument("--debug", action="store_true",
                        help="모든 문항의 raw 모델 출력을 표시 (응답 파싱 문제 진단용)")
    parser.add_argument("--debug_n", type=int, default=3,
                        help="debug=False일 때 첫 N개 문항만 raw 출력 (기본 3, sanity check용)")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR,
                        help="Output directory for results")

    args = parser.parse_args()

    print(f"\n{'#'*60}")
    print("PAS Evaluation: Base vs Steered Model")
    print(f"{'#'*60}")

    # 데이터 로드
    print("\nLoading data...")
    items = load_item_keys()
    samples = load_samples()
    trait_indices = get_trait_indices()

    print(f"Loaded {len(items)} items, {len(samples)} samples")

    # 모델 로드
    model, tokenizer = load_model(args.model_name, args.use_4bit)

    # Steering 초기화
    steering = ActivationSteering(model, tokenizer, args.model_name)

    # 평가할 trait 결정
    traits_to_eval = TRAITS if args.evaluate_all else ([args.trait] if args.trait else TRAITS)

    all_results = {}

    for trait in traits_to_eval:
        # Intervention 파일 로드
        interventions = None
        intervention_file = None  # base_only=True일 때도 정의되어 있어야 함
        if not args.base_only:
            intervention_file = args.intervention_file
            if not intervention_file:
                intervention_file = find_latest_intervention(args.output_dir, trait)

            if intervention_file and os.path.exists(intervention_file):
                print(f"\nLoading interventions from: {intervention_file}")
                with open(intervention_file, 'rb') as f:
                    interventions = pickle.load(f)
                print(f"  Loaded {sum(len(h) for h in interventions.values())} heads")
            else:
                print(f"\nNo intervention file found for {trait}, evaluating base model only")

        # 평가 실행
        results = evaluate_trait(
            model=model,
            tokenizer=tokenizer,
            model_name=args.model_name,
            items=items,
            samples=samples,
            trait_indices=trait_indices,
            trait=trait,
            interventions=interventions,
            alpha=args.alpha,
            steering=steering,
            debug=args.debug,
        )

        results['intervention_file'] = intervention_file if intervention_file else None
        all_results[trait] = results
        print_evaluation_results(results)

    # 결과 저장
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    results_file = os.path.join(
        args.output_dir,
        f"evaluation_results_{timestamp}.json"
    )
    os.makedirs(args.output_dir, exist_ok=True)
    
    output = {
        'meta': {
            'timestamp': timestamp,
            'model_name': args.model_name,
            'alpha': args.alpha,
            'intervention_files': {
                trait: all_results[trait].get('intervention_file')
                for trait in all_results
            },
        },
        'results': all_results
    }

    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(output, f, indent=2, ensure_ascii=False, default=str)
    print(f"\nResults saved to: {results_file}")


if __name__ == "__main__":
    main()