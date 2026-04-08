"""
benchmark_math.py
=================
Base 모델 vs SAE-steered 모델의 수학 benchmark 성능 비교

데이터셋: gsm8k, svamp, mmlu (sRE2_datasets/)
- cleaning_status == "rejected" 행 제거
- platinum_prompt 를 입력, platinum_target 을 정답으로 사용
- 정답 추출: 모델 응답에서 마지막 숫자 파싱

실행 예시:
    # SE high steering vs baseline
    python benchmark_math.py --trait se --direction high --coeff 450

    # baseline만
    python benchmark_math.py --base_only

    # 특정 데이터셋만
    python benchmark_math.py --trait se --direction low --coeff 250 --datasets gsm8k svamp

결과: benchmark_output/ 폴더에 CSV(per-item) + JSON(summary) 저장
"""

import argparse
import os
import sys
import glob
import json
import torch
import pandas as pd
from datetime import datetime
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_NAME, OUTPUT_DIR, TRAITS, TRAIT_NAMES, DEFAULT_STEERING_COEFF, SAE_LAYER
from sae_steerer import SAESteerer, SAESteeringConfig

# ── 경로 설정 ─────────────────────────────────────────────

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

DATASETS = {
    'gsm8k':     os.path.join(PROJECT_ROOT, 'Smart_RE2', 'sRE2_datasets', 'gsm8k_add_task.parquet'),
    'svamp':     os.path.join(PROJECT_ROOT, 'Smart_RE2', 'sRE2_datasets', 'svamp_add_task.parquet'),
    'mmlu':      os.path.join(PROJECT_ROOT, 'Smart_RE2', 'sRE2_datasets', 'mmlu_add_task.parquet'),
    'singleq':   os.path.join(PROJECT_ROOT, 'Smart_RE2', 'sRE2_datasets', 'singleq_add_task.parquet'),
    'singleop':  os.path.join(PROJECT_ROOT, 'Smart_RE2', 'sRE2_datasets', 'singleop_add_task.parquet'),
    'multiarith':os.path.join(PROJECT_ROOT, 'Smart_RE2', 'sRE2_datasets', 'multiarith_add_task.parquet'),
}

# 데이터셋별 파싱 전략 (Smart_RE2/utils.py의 get_parse_fn과 동일)
DATASET_PARSING_STRATEGY = {
    'gsm8k':      'math',
    'svamp':      'math',
    'mmlu':       'multiple_choice',
    'singleq':    'math',
    'singleop':   'math',
    'multiarith': 'math',
}

BENCHMARK_OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'benchmark_output')

# Smart_RE2/utils.py를 import path에 추가
sys.path.insert(0, os.path.join(PROJECT_ROOT, 'Smart_RE2'))
from utils import get_parse_fn


# ── 데이터 로드 ───────────────────────────────────────────

def load_dataset(name: str, path: str) -> pd.DataFrame:
    import re
    import numpy as np
    df = pd.read_parquet(path)
    before = len(df)
    df = df[df['cleaning_status'] != 'rejected'].reset_index(drop=True)
    print(f"  [{name}] {before} → {len(df)} rows (rejected 제거)")
    # platinum_target: CSV 저장 후 재로드 시 문자열이 될 수 있으므로 list로 정규화
    def parse_target(x):
        if isinstance(x, list):
            return x
        return re.findall(r"'(.*?)'", str(x))
    df['platinum_target'] = df['platinum_target'].apply(parse_target)
    return df


# ── 답 추출 및 정오 판정 ──────────────────────────────────

def is_correct(extracted: str, targets: list) -> bool:
    """utils.py의 parse_fn이 추출한 문자열과 platinum_target 비교 (eval_pb.py와 동일)"""
    if not extracted:
        return False
    for t in targets:
        if extracted.lower().strip() == str(t).strip().lower():
            return True
    return False


# ── 모델 로드 ─────────────────────────────────────────────

def load_model(model_name: str, device: str = 'cuda', use_4bit: bool = False):
    print(f"Loading model: {model_name} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name, quantization_config=bnb,
            device_map='auto', torch_dtype=torch.bfloat16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=torch.bfloat16, device_map='auto'
        )
    model.eval()
    print(f"  Loaded ({model.config.num_hidden_layers} layers)")
    return model, tokenizer


# ── Vector 로드 ───────────────────────────────────────────

def find_latest_vector_file(output_dir: str, trait: str) -> str:
    pattern = os.path.join(output_dir, f'sae_vectors_{trait}_*.pt')
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: os.path.basename(f))


def build_config(vector_file: str, coeff: float) -> SAESteeringConfig:
    data = torch.load(vector_file, map_location='cpu', weights_only=True)
    print(f"  Vector: {os.path.basename(vector_file)}, "
          f"features={len(data['feature_indices'])}, "
          f"norm={data['combined_vector'].norm().item():.4f}")
    return SAESteeringConfig(
        trait=data['trait'],
        feature_indices=data['feature_indices'],
        combined_vector=data['combined_vector'],
        coeff=coeff,
        layer=SAE_LAYER
    )


# ── 추론 ─────────────────────────────────────────────────

def run_inference(
    model,
    tokenizer,
    prompts: list,
    device: str,
    max_new_tokens: int = 512,
    desc: str = 'Inference'
) -> list:
    """greedy decoding으로 응답 생성 (benchmark용 재현성 확보)"""
    responses = []
    for prompt in tqdm(prompts, desc=desc):
        messages = [{'role': 'user', 'content': prompt}]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = tokenizer(input_text, return_tensors='pt').input_ids.to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        new_tokens = output_ids[0][input_ids.shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        responses.append(response)

    return responses


# ── 평가 ─────────────────────────────────────────────────

def evaluate(responses: list, targets_list: list, dataset_name: str) -> dict:
    """utils.py의 get_parse_fn을 사용해 응답 파싱 후 정오 판정"""
    strategy = DATASET_PARSING_STRATEGY[dataset_name]
    parse_fn = get_parse_fn(strategy)

    results = []
    for resp, targets in zip(responses, targets_list):
        extracted = parse_fn(resp)
        correct = is_correct(extracted, targets)
        results.append({'extracted': extracted, 'correct': correct})
    accuracy = sum(r['correct'] for r in results) / len(results) if results else 0.0
    return {'accuracy': accuracy, 'per_item': results}


# ── 저장 ─────────────────────────────────────────────────

def save_results(
    dataset_name: str,
    df: pd.DataFrame,
    baseline_eval: dict,
    steered_eval: dict | None,
    steering_label: str,
    timestamp: str
):
    os.makedirs(BENCHMARK_OUTPUT_DIR, exist_ok=True)

    # Per-item CSV
    out_df = df[['platinum_prompt', 'platinum_target']].copy()
    out_df['base_response']  = list(df['_base_response'])
    out_df['base_extracted'] = [r['extracted'] for r in baseline_eval['per_item']]
    out_df['base_correct']   = [r['correct']   for r in baseline_eval['per_item']]

    if steered_eval is not None:
        out_df['steered_response']  = list(df['_steered_response'])
        out_df['steered_extracted'] = [r['extracted'] for r in steered_eval['per_item']]
        out_df['steered_correct']   = [r['correct']   for r in steered_eval['per_item']]

    csv_path = os.path.join(
        BENCHMARK_OUTPUT_DIR,
        f'benchmark_{dataset_name}_{steering_label}_{timestamp}.csv'
    )
    out_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  Saved CSV: {csv_path}")
    return csv_path


# ── 메인 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Math Benchmark: Base vs SAE-Steered')
    parser.add_argument('--model_name',     type=str,   default=MODEL_NAME)
    parser.add_argument('--trait',          type=str,   default=None, choices=TRAITS)
    parser.add_argument('--direction',      type=str,   default='high', choices=['high', 'low'])
    parser.add_argument('--coeff',          type=float, default=DEFAULT_STEERING_COEFF)
    parser.add_argument('--base_only',      action='store_true', help='Baseline만 실행')
    parser.add_argument('--datasets',       type=str,   nargs='+', default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()),
                        help='평가할 데이터셋 (default: gsm8k svamp mmlu)')
    parser.add_argument('--max_new_tokens', type=int,   default=512)
    parser.add_argument('--device',         type=str,   default='cuda')
    parser.add_argument('--use_4bit',       action='store_true')
    parser.add_argument('--output_dir',     type=str,   default=OUTPUT_DIR)
    args = parser.parse_args()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # steering label (파일명용)
    if args.base_only or args.trait is None:
        steering_label = 'baseline'
    else:
        steering_label = f'{args.trait}_{args.direction}_c{int(args.coeff)}'

    print('\n' + '='*60)
    print('Math Benchmark: Base vs SAE-Steered Gemma 2B IT')
    print('='*60)
    print(f'Datasets:  {args.datasets}')
    print(f'Steering:  {steering_label}')
    print(f'Output:    {BENCHMARK_OUTPUT_DIR}')

    # 모델 로드
    model, tokenizer = load_model(args.model_name, args.device, args.use_4bit)
    device = args.device
    steerer = SAESteerer(model, tokenizer)

    # Steering config 준비
    steer_config = None
    if not args.base_only and args.trait:
        vf = find_latest_vector_file(args.output_dir, args.trait)
        if vf is None:
            print(f"ERROR: No vector file for '{args.trait}'. Run main_find_features.py first.")
            sys.exit(1)
        steer_config = build_config(vf, args.coeff)

    # 결과 summary
    summary = {
        'timestamp': timestamp,
        'model':     args.model_name,
        'steering':  steering_label,
        'results':   {}
    }

    for ds_name in args.datasets:
        ds_path = DATASETS[ds_name]
        print(f'\n{"#"*60}')
        print(f'Dataset: {ds_name}')
        print(f'{"#"*60}')

        df = load_dataset(ds_name, ds_path)
        prompts     = df['platinum_prompt'].tolist()
        targets_all = df['platinum_target'].tolist()  # list of list

        # ── Baseline ─────────────────────────────────────
        print('\n[Baseline]')
        steerer.reset()
        base_responses = run_inference(
            model, tokenizer, prompts, device,
            max_new_tokens=args.max_new_tokens,
            desc=f'  {ds_name} baseline'
        )
        df['_base_response'] = base_responses
        base_eval = evaluate(base_responses, targets_all, ds_name)
        print(f'  Accuracy: {base_eval["accuracy"]:.4f} ({sum(r["correct"] for r in base_eval["per_item"])}/{len(df)})')

        # ── Steered ──────────────────────────────────────
        steered_eval = None
        if steer_config is not None:
            print(f'\n[Steered: {steering_label}]')
            steerer.apply_steering(steer_config, direction=args.direction)
            steered_responses = run_inference(
                model, tokenizer, prompts, device,
                max_new_tokens=args.max_new_tokens,
                desc=f'  {ds_name} steered'
            )
            steerer.reset()
            df['_steered_response'] = steered_responses
            steered_eval = evaluate(steered_responses, targets_all, ds_name)
            print(f'  Accuracy: {steered_eval["accuracy"]:.4f} ({sum(r["correct"] for r in steered_eval["per_item"])}/{len(df)})')
            delta = steered_eval['accuracy'] - base_eval['accuracy']
            print(f'  Δ (steered - base): {delta:+.4f}')

        # ── 저장 ─────────────────────────────────────────
        save_results(ds_name, df, base_eval, steered_eval, steering_label, timestamp)

        summary['results'][ds_name] = {
            'n':               len(df),
            'base_accuracy':   round(base_eval['accuracy'], 4),
            'steered_accuracy': round(steered_eval['accuracy'], 4) if steered_eval else None,
            'delta':           round(steered_eval['accuracy'] - base_eval['accuracy'], 4) if steered_eval else None,
        }

    # ── Summary JSON 저장 ─────────────────────────────────
    os.makedirs(BENCHMARK_OUTPUT_DIR, exist_ok=True)
    summary_path = os.path.join(
        BENCHMARK_OUTPUT_DIR,
        f'summary_{steering_label}_{timestamp}.json'
    )
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f'\nSummary saved: {summary_path}')

    # ── 최종 출력 ─────────────────────────────────────────
    print(f'\n{"="*60}')
    print('Benchmark Complete!')
    print(f'{"="*60}')
    print(f'{"Dataset":<10} {"Base":>8} {"Steered":>10} {"Δ":>8}')
    print('-' * 40)
    for ds_name, r in summary['results'].items():
        base_str    = f'{r["base_accuracy"]:.4f}'
        steered_str = f'{r["steered_accuracy"]:.4f}' if r['steered_accuracy'] is not None else '   -'
        delta_str   = f'{r["delta"]:+.4f}' if r['delta'] is not None else '   -'
        print(f'{ds_name:<10} {base_str:>8} {steered_str:>10} {delta_str:>8}')

    steerer.reset()


if __name__ == '__main__':
    main()
