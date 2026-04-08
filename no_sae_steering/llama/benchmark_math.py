"""
benchmark_math.py
=================
Math Benchmark: Base 또는 No-SAE Steered 중 하나만 추론

실행 예시:
    python benchmark_math.py --base_only
    python benchmark_math.py --trait se --direction high --coeff 5
    python benchmark_math.py --trait se --direction high --coeff 5 --use_mean_diff

결과: benchmark_output/ 폴더에 CSV(per-item) + JSON(summary) 저장
"""

import argparse
import os
import sys
import glob
import json
import re
import torch
import pandas as pd
from datetime import datetime
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForCausalLM

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import MODEL_NAME, OUTPUT_DIR, TRAITS, TRAIT_NAMES, DEFAULT_STEERING_COEFF, STEERING_LAYER
from steerer import Steerer, SteeringConfig
from utils import get_parse_fn

# ── 경로 설정 ─────────────────────────────────────────────

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATA_DIR     = os.path.join(SCRIPT_DIR, 'math_dataset')

DATASETS = {
    'gsm8k':     os.path.join(DATA_DIR, 'gsm8k_add_task.parquet'),
    'svamp':     os.path.join(DATA_DIR, 'svamp_add_task.parquet'),
    'mmlu':      os.path.join(DATA_DIR, 'mmlu_add_task.parquet'),
    'singleq':   os.path.join(DATA_DIR, 'singleq_add_task.parquet'),
    'singleop':  os.path.join(DATA_DIR, 'singleop_add_task.parquet'),
    'multiarith':os.path.join(DATA_DIR, 'multiarith_add_task.parquet'),
}

DATASET_PARSING_STRATEGY = {
    'gsm8k':      'math',
    'svamp':      'math',
    'mmlu':       'multiple_choice',
    'singleq':    'math',
    'singleop':   'math',
    'multiarith': 'math',
}

BENCHMARK_OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'benchmark_output')


# ── 데이터 로드 ───────────────────────────────────────────

def load_dataset(name: str, path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    before = len(df)
    df = df[df['cleaning_status'] != 'rejected'].reset_index(drop=True)
    print(f"  [{name}] {before} → {len(df)} rows (rejected 제거)")
    def parse_target(x):
        if isinstance(x, list):
            return x
        return re.findall(r"'(.*?)'", str(x))
    df['platinum_target'] = df['platinum_target'].apply(parse_target)
    return df


# ── 답 추출 및 정오 판정 ──────────────────────────────────

def is_correct(extracted: str, targets: list) -> bool:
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
    pattern = os.path.join(output_dir, f'vectors_{trait}_*.pt')
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: os.path.basename(f))


def build_config(vector_file: str, coeff: float, use_mean_diff: bool = False) -> SteeringConfig:
    data = torch.load(vector_file, map_location='cpu', weights_only=True)
    vec_type = "mean_diff" if use_mean_diff else "combined"
    vec = data.get('mean_diff_vector', data['combined_vector']) if use_mean_diff else data['combined_vector']
    print(f"  Vector: {os.path.basename(vector_file)}, "
          f"type={vec_type}, "
          f"norm={vec.norm().item():.4f}")
    return SteeringConfig(
        trait=data['trait'],
        feature_indices=data['feature_indices'],
        combined_vector=data['combined_vector'],
        mean_diff_vector=data.get('mean_diff_vector'),
        coeff=coeff,
        layer=data.get('layer', STEERING_LAYER),
        use_mean_diff=use_mean_diff,
    )


# ── 추론 ─────────────────────────────────────────────────

def run_inference(
    model,
    tokenizer,
    prompts: list,
    device: str,
    max_new_tokens: int = 512,
    batch_size: int = 8,
    desc: str = 'Inference'
) -> list:
    # left-padding 설정 (batch generation 필수)
    tokenizer.padding_side = 'left'
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    # chat template 적용
    all_input_texts = []
    for prompt in prompts:
        messages = [{'role': 'user', 'content': prompt}]
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        all_input_texts.append(input_text)

    responses = [None] * len(prompts)
    n_batches = (len(prompts) + batch_size - 1) // batch_size

    for batch_idx in tqdm(range(n_batches), desc=desc):
        start = batch_idx * batch_size
        end   = min(start + batch_size, len(prompts))
        batch_texts = all_input_texts[start:end]

        encoded = tokenizer(
            batch_texts, return_tensors='pt',
            padding=True, truncation=False
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )

        for i, (inp_len, out_ids) in enumerate(
            zip(encoded['attention_mask'].sum(dim=1), output_ids)
        ):
            new_tokens = out_ids[inp_len:]
            response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            responses[start + i] = response

    return responses


# ── 평가 ─────────────────────────────────────────────────

def evaluate(responses: list, targets_list: list, dataset_name: str) -> dict:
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
    eval_result: dict,
    steering_label: str,
    timestamp: str
):
    os.makedirs(BENCHMARK_OUTPUT_DIR, exist_ok=True)

    out_df = df[['platinum_prompt', 'platinum_target']].copy()
    out_df['response']  = list(df['_response'])
    out_df['extracted'] = [r['extracted'] for r in eval_result['per_item']]
    out_df['correct']   = [r['correct']   for r in eval_result['per_item']]

    csv_path = os.path.join(
        BENCHMARK_OUTPUT_DIR,
        f'benchmark_{dataset_name}_{steering_label}_{timestamp}.csv'
    )
    out_df.to_csv(csv_path, index=False, encoding='utf-8-sig')
    print(f"  Saved CSV: {csv_path}")
    return csv_path


# ── 메인 ─────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Math Benchmark: Base OR No-SAE Steered (single inference)')
    parser.add_argument('--model_name',     type=str,   default=MODEL_NAME)
    parser.add_argument('--trait',          type=str,   default=None, choices=TRAITS)
    parser.add_argument('--direction',      type=str,   default='high', choices=['high', 'low'])
    parser.add_argument('--coeff',          type=float, default=DEFAULT_STEERING_COEFF)
    parser.add_argument('--base_only',      action='store_true', help='Baseline만 실행')
    parser.add_argument('--use_mean_diff',  action='store_true',
                        help='Mean diff vector (4096-d) 사용')
    parser.add_argument('--datasets',       type=str,   nargs='+', default=list(DATASETS.keys()),
                        choices=list(DATASETS.keys()))
    parser.add_argument('--max_new_tokens', type=int,   default=512)
    parser.add_argument('--batch_size',     type=int,   default=8)
    parser.add_argument('--device',         type=str,   default='cuda')
    parser.add_argument('--use_4bit',       action='store_true')
    parser.add_argument('--output_dir',     type=str,   default=OUTPUT_DIR)
    args = parser.parse_args()

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    is_steered = not args.base_only and args.trait is not None
    if is_steered:
        vec_suffix = '_meandiff' if args.use_mean_diff else ''
        steering_label = f'{args.trait}_{args.direction}_c{args.coeff}{vec_suffix}'
    else:
        steering_label = 'baseline'

    print('\n' + '='*60)
    print('Math Benchmark: Single Inference (Base or Steered)')
    print('='*60)
    print(f'Datasets:  {args.datasets}')
    print(f'Mode:      {steering_label}')
    print(f'Output:    {BENCHMARK_OUTPUT_DIR}')

    model, tokenizer = load_model(args.model_name, args.device, args.use_4bit)
    device = args.device
    steerer = Steerer(model, tokenizer)

    # Steering 설정 (steered 모드일 때만)
    if is_steered:
        vf = find_latest_vector_file(args.output_dir, args.trait)
        if vf is None:
            print(f"ERROR: No vector file for '{args.trait}'. Run main_find_features.py first.")
            sys.exit(1)
        steer_config = build_config(vf, args.coeff, use_mean_diff=args.use_mean_diff)
        steerer.apply_steering(steer_config, direction=args.direction)

    summary = {
        'timestamp': timestamp,
        'model':     args.model_name,
        'steering':  steering_label,
        'parse_fn':  'utils.py (imported)',
        'results':   {}
    }

    for ds_name in args.datasets:
        ds_path = DATASETS[ds_name]
        print(f'\n{"#"*60}')
        print(f'Dataset: {ds_name}')
        print(f'{"#"*60}')

        df = load_dataset(ds_name, ds_path)
        prompts     = df['platinum_prompt'].tolist()
        targets_all = df['platinum_target'].tolist()

        responses = run_inference(
            model, tokenizer, prompts, device,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            desc=f'  {ds_name} ({steering_label})'
        )
        df['_response'] = responses
        eval_result = evaluate(responses, targets_all, ds_name)
        n_correct = sum(r['correct'] for r in eval_result['per_item'])
        print(f'  Accuracy: {eval_result["accuracy"]:.4f} ({n_correct}/{len(df)})')

        save_results(ds_name, df, eval_result, steering_label, timestamp)

        summary['results'][ds_name] = {
            'n':        len(df),
            'accuracy': round(eval_result['accuracy'], 4),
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
    print(f'{"Dataset":<10} {"Accuracy":>10}')
    print('-' * 22)
    for ds_name, r in summary['results'].items():
        print(f'{ds_name:<10} {r["accuracy"]:>10.4f}')

    steerer.reset()


if __name__ == '__main__':
    main()
