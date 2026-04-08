"""
debug_inputs.py
===============
main_find_features.py 실행 시 모델에 들어가는 입력 시각화

확인 항목:
  1. TRAIT_DESCRIPTIONS - trait별 raw 설명 문장
  2. Chat template 적용 후 실제 모델 입력 텍스트
  3. 토큰 길이
  4. (--run_model) Layer activation 통계 + SAE feature 통계
     + High Top-K features (scores_high = high_mean - low_mean)
     + Low  Top-K features (scores_low  = low_mean  - high_mean)

출력:
  - 콘솔: 미리보기
  - outputs/debug_inputs_{timestamp}.json: 전체 내용 저장

실행 예시:
    # 입력 확인만 (모델 로드 없음, 빠름)
    python debug_inputs.py
    python debug_inputs.py --trait se

    # chat template 전문 출력
    python debug_inputs.py --trait se --show_full

    # 모델 실행 포함 (activation + SAE 통계)
    python debug_inputs.py --trait se --run_model
"""

import argparse
import json
import os
from datetime import datetime

from transformers import AutoTokenizer

from config import (
    MODEL_NAME, TRAITS, TRAIT_NAMES, TRAIT_DESCRIPTIONS,
    SAE_LAYER, TOP_K_FEATURES, OUTPUT_DIR
)


# ── 1. Chat template 포맷 ─────────────────────────────────


def format_descriptions(tokenizer, trait: str) -> dict:
    """
    trait의 high/low 설명 문장에 chat template 적용

    Returns:
        {'high': [{raw_text, formatted, n_tokens}, ...], 'low': [...]}
    """
    result = {}
    for level in ['high', 'low']:
        texts = TRAIT_DESCRIPTIONS.get((trait, level), [])
        items = []
        for text in texts:
            messages = [{"role": "user", "content": text}]
            fmt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            n_tokens = tokenizer(fmt, return_tensors="pt").input_ids.shape[1]
            items.append({
                'raw_text':  text,
                'formatted': fmt,
                'n_tokens':  n_tokens,
            })
        result[level] = items
    return result


# ── 2. 콘솔 출력 ─────────────────────────────────────────


def print_trait_debug(trait: str, formatted: dict, show_full: bool = False):
    print(f"\n{'='*70}")
    print(f"[{TRAIT_NAMES[trait].upper()}  ({trait.upper()})]")
    print(f"{'='*70}")

    for level in ['high', 'low']:
        items = formatted[level]
        print(f"\n  ── {level.upper()} ({len(items)} descriptions) ──")
        for i, item in enumerate(items):
            print(f"\n  [{i+1}] {item['n_tokens']} tokens | raw: {item['raw_text']}")
            if show_full:
                print("       formatted (chat template applied):")
                for line in item['formatted'].split('\n'):
                    print(f"       │ {line}")
            else:
                preview = item['formatted'].replace('\n', '↵')[:200]
                print(f"       formatted preview: {preview}…")


# ── 3. 모델 실행 디버그 ───────────────────────────────────


def run_model_debug(trait: str, formatted: dict, model_name: str, device: str) -> dict:
    """
    실제 모델을 돌려서:
      - layer 12 activation 통계
      - SAE feature activation 통계
      - High Top-K / Low Top-K discriminating feature 목록 (대칭)
    """
    import torch
    import numpy as np
    from transformers import AutoModelForCausalLM
    from config import SAE_RELEASE, SAE_ID
    from sae_loader import load_sae
    from feature_finder import compute_feature_activations

    print(f"\n{'='*70}")
    print(f"[Model Debug] {TRAIT_NAMES[trait]} ({trait.upper()})")
    print(f"{'='*70}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    print(f"\nLoading model ({model_name})...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map='auto'
    )
    model.eval()
    print(f"  {model.config.num_hidden_layers} layers, hidden={model.config.hidden_size}")

    print(f"\nLoading SAE ({SAE_RELEASE} / {SAE_ID})...")
    sae, _ = load_sae(device=device)
    print(f"  W_dec shape: {tuple(sae.W_dec.shape)}")

    # layer activation 추출
    all_acts = {}
    for level in ['high', 'low']:
        items = formatted[level]
        level_acts = []
        print(f"\nExtracting layer {SAE_LAYER} activations ({level}, {len(items)} texts)...")

        for idx, item in enumerate(items):
            input_ids = tokenizer(
                item['formatted'], return_tensors="pt"
            ).input_ids.to(device)
            store = {}

            def hook_fn(module, input, output, _store=store):
                hidden = output[0] if isinstance(output, tuple) else output
                _store['act'] = hidden[:, -1, :].detach().cpu().float()

            handle = model.model.layers[SAE_LAYER].register_forward_hook(hook_fn)
            with torch.no_grad():
                model(input_ids)
            handle.remove()

            if 'act' in store:
                level_acts.append(store['act'][0])
                print(f"  [{idx+1}/{len(items)}] seq_len={input_ids.shape[1]}, "
                      f"act_norm={store['act'][0].norm().item():.4f}")

        acts_tensor = torch.stack(level_acts, dim=0)  # (N, d_model)
        all_acts[level] = acts_tensor

        print(f"  → shape={tuple(acts_tensor.shape)}, "
              f"mean_norm={acts_tensor.norm(dim=-1).mean().item():.4f}, "
              f"mean={acts_tensor.mean().item():.6f}, std={acts_tensor.std().item():.6f}")

    # SAE encode
    print(f"\nEncoding through SAE...")
    high_feat = compute_feature_activations(sae, all_acts['high'])
    low_feat  = compute_feature_activations(sae, all_acts['low'])

    high_mean = high_feat.mean(dim=0).numpy()
    low_mean  = low_feat.mean(dim=0).numpy()

    n_high_active = (high_feat > 0).float().sum(dim=-1).mean().item()
    n_low_active  = (low_feat  > 0).float().sum(dim=-1).mean().item()
    print(f"  High: avg {n_high_active:.1f} active features / sample")
    print(f"  Low:  avg {n_low_active:.1f} active features / sample")

    top_k = TOP_K_FEATURES

    def top_k_table(scores, label):
        indices = scores.argsort()[-top_k:][::-1]
        print(f"\n{label} Top-{top_k} features:")
        print(f"  {'Rank':>4} {'FeatIdx':>8} {'Score':>10} {'High':>10} {'Low':>10}")
        print(f"  {'─'*46}")
        rows = []
        for rank, fidx in enumerate(indices):
            print(f"  {rank+1:>4} {fidx:>8} {scores[fidx]:>10.4f} "
                  f"{high_mean[fidx]:>10.4f} {low_mean[fidx]:>10.4f}")
            rows.append({
                'rank': rank + 1,
                'feature_idx': int(fidx),
                'score':     float(scores[fidx]),
                'high_mean': float(high_mean[fidx]),
                'low_mean':  float(low_mean[fidx]),
            })
        return rows

    scores_high = high_mean - low_mean
    scores_low  = low_mean  - high_mean

    high_rows = top_k_table(scores_high, "HIGH (high_mean - low_mean)")
    low_rows  = top_k_table(scores_low,  "LOW  (low_mean - high_mean)")

    return {
        'layer': SAE_LAYER,
        'high_n_active_per_sample': n_high_active,
        'low_n_active_per_sample':  n_low_active,
        'high_top_k_features': high_rows,
        'low_top_k_features':  low_rows,
    }


# ── 4. main ──────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Debug inputs for main_find_features.py"
    )
    parser.add_argument("--trait", type=str, default=None, choices=TRAITS,
                        help="특정 trait만 확인 (default: all)")
    parser.add_argument("--show_full", action="store_true",
                        help="chat template 전문 출력")
    parser.add_argument("--run_model", action="store_true",
                        help="모델 실행하여 activation + SAE 통계 출력")
    parser.add_argument("--model_name", type=str, default=MODEL_NAME)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output_dir", type=str, default=OUTPUT_DIR)
    args = parser.parse_args()

    traits_to_check = [args.trait] if args.trait else TRAITS

    print(f"\n{'#'*70}")
    print("Debug: main_find_features.py inputs")
    print(f"{'#'*70}")
    print(f"Model:     {args.model_name}")
    print(f"Traits:    {traits_to_check}")
    print(f"SAE layer: {SAE_LAYER}")
    print(f"Top-K:     {TOP_K_FEATURES}")

    print(f"\nLoading tokenizer ({args.model_name})...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    print("  Done.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_debug = {}

    for trait in traits_to_check:
        formatted = format_descriptions(tokenizer, trait)
        print_trait_debug(trait, formatted, show_full=args.show_full)

        all_debug[trait] = {
            level: [
                {
                    'raw_text':  item['raw_text'],
                    'n_tokens':  item['n_tokens'],
                    'formatted': item['formatted'],
                }
                for item in items
            ]
            for level, items in formatted.items()
        }

        if args.run_model:
            stats = run_model_debug(trait, formatted, args.model_name, args.device)
            all_debug[trait]['model_stats'] = stats

    # 저장
    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, f"debug_inputs_{timestamp}.json")
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(all_debug, f, indent=2, ensure_ascii=False)

    # 요약
    print(f"\n\n{'#'*70}")
    print("Summary")
    print(f"{'#'*70}")
    for trait in traits_to_check:
        d = all_debug[trait]
        n_h = len(d['high'])
        n_l = len(d['low'])
        avg_tok_h = sum(x['n_tokens'] for x in d['high']) / max(n_h, 1)
        avg_tok_l = sum(x['n_tokens'] for x in d['low'])  / max(n_l, 1)
        print(f"\n{TRAIT_NAMES[trait]} ({trait.upper()}):")
        print(f"  High: {n_h} descriptions, avg {avg_tok_h:.1f} tokens")
        print(f"  Low:  {n_l} descriptions, avg {avg_tok_l:.1f} tokens")

    print(f"\nDebug output saved to: {out_file}")


if __name__ == '__main__':
    main()
