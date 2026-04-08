"""
feature_finder.py
=================
No-SAE Residual Stream Feature 탐색 (layer 15)

SAE 없이 residual stream의 4096 차원에서 직접
high vs low conversation activation 차이가 큰 차원을 찾아 steering vector 생성.

High source: questionnaire_items_gpt4o_mini_se_high_*.json
Low source:  questionnaire_items_gpt4o_mini_se_low_*.json
  (question_form, response) QA 쌍 → forward →
  assistant response 마지막 토큰의 residual stream activation 추출

Score: high_mean_act - low_mean_act (per dimension)
Hook 위치: model.model.layers[layer] (residual stream output)
"""

import json
import os
import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm

from config import (
    STEERING_LAYER, TOP_K_FEATURES, TRAIT_DESCRIPTIONS,
    TRAITS, TRAIT_NAMES, MODEL_HIDDEN_SIZE, SCRIPT_DIR
)

# QA JSON 파일 경로 (trait → level → file list)
QA_JSON_FILES = {
    'se': {
        'high': [
            os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_high_1.json'),
            os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_high_2.json'),
            os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_high_3.json'),
        ],
        'low': [
            os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_low_1.json'),
            os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_low_2.json'),
            os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_mini_se_low_3.json'),
        ],
    }
}


def load_qa_pairs(trait: str, level: str) -> List[Tuple[str, str]]:
    """JSON 파일에서 (question_form, response) 쌍 로드"""
    files = QA_JSON_FILES.get(trait, {}).get(level, [])
    pairs = []
    for path in files:
        if not os.path.exists(path):
            print(f"  WARNING: QA file not found: {path}")
            continue
        with open(path, 'r', encoding='utf-8') as f:
            items = json.load(f)
        for item in items:
            q = item.get('question_form', '').strip()
            r = item.get('response', '').strip()
            if q and r:
                pairs.append((q, r))
    print(f"  Loaded {len(pairs)} QA pairs for trait '{trait}' ({level})")
    return pairs


def extract_residual_activations_from_qa(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    layer_idx: int = STEERING_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    [user: question_form, assistant: response] conversation을 forward하고
    assistant response의 마지막 토큰 residual stream activation 추출

    Hook 위치: model.model.layers[layer] (layer output = residual stream)

    Returns:
        activations: shape (len(qa_pairs), d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(qa_pairs, desc=f"Extracting layer {layer_idx} residual activations (QA)") \
               if show_progress else qa_pairs

    for question, response in iterator:
        messages = [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": response},
        ]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        store = {}

        def hook_fn(module, input, output):
            # accelerate device_map='auto' 시 output이 tensor 직접 반환
            hidden = output[0] if isinstance(output, tuple) else output
            store['act'] = hidden[:, -1, :].detach().cpu().float()

        handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if 'act' in store:
            all_acts.append(store['act'][0])

    return torch.stack(all_acts, dim=0)  # (N, 4096)


def extract_residual_activations(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int = STEERING_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    [user: text] + generation_prompt → last token residual stream activation 추출

    Returns:
        activations: shape (len(texts), d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(texts, desc=f"Extracting layer {layer_idx} residual activations") \
               if show_progress else texts

    for text in iterator:
        messages = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        store = {}

        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            store['act'] = hidden[:, -1, :].detach().cpu().float()

        handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if 'act' in store:
            all_acts.append(store['act'][0])

    return torch.stack(all_acts, dim=0)  # (N, 4096)


def find_discriminating_features(
    model,
    tokenizer,
    trait: str,
    top_k: int = TOP_K_FEATURES,
    layer_idx: int = STEERING_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> Dict:
    """
    Trait에 대해 high vs low를 판별하는 residual stream 차원 탐색

    High source: QA pairs (없으면 TRAIT_DESCRIPTIONS fallback)
    Low source:  QA pairs (없으면 TRAIT_DESCRIPTIONS fallback)
    Score: high_mean_act - low_mean_act (per dimension, d_model=4096)

    Top-k 차원의 unit vector를 score-weighted 합산하여 combined steering vector 생성.

    Returns:
        {trait, feature_indices, feature_scores, high_mean_acts, low_mean_acts,
         steering_vectors, combined_vector, mean_diff_vector}
    """
    trait_name = TRAIT_NAMES[trait]
    print(f"\n[{trait_name}] Finding discriminating residual dimensions (layer {layer_idx})...")

    # High source
    high_pairs = load_qa_pairs(trait, 'high')
    if high_pairs:
        print(f"  High source: QA pairs ({len(high_pairs)} items)")
        high_acts = extract_residual_activations_from_qa(
            model, tokenizer, high_pairs, layer_idx=layer_idx,
            device=device, show_progress=show_progress
        )
    else:
        high_texts = TRAIT_DESCRIPTIONS[(trait, 'high')]
        print(f"  High source: TRAIT_DESCRIPTIONS ({len(high_texts)} items, fallback)")
        high_acts = extract_residual_activations(
            model, tokenizer, high_texts, layer_idx=layer_idx,
            device=device, show_progress=show_progress
        )

    # Low source
    low_pairs = load_qa_pairs(trait, 'low')
    if low_pairs:
        print(f"  Low source: QA pairs ({len(low_pairs)} items)")
        low_acts = extract_residual_activations_from_qa(
            model, tokenizer, low_pairs, layer_idx=layer_idx,
            device=device, show_progress=show_progress
        )
    else:
        low_texts = TRAIT_DESCRIPTIONS[(trait, 'low')]
        print(f"  Low source: TRAIT_DESCRIPTIONS ({len(low_texts)} items, fallback)")
        low_acts = extract_residual_activations(
            model, tokenizer, low_texts, layer_idx=layer_idx,
            device=device, show_progress=show_progress
        )

    # 차원별 mean activation 계산
    high_mean = high_acts.mean(dim=0).numpy()  # (4096,)
    low_mean  = low_acts.mean(dim=0).numpy()   # (4096,)
    scores    = high_mean - low_mean           # (4096,)

    # Top-k 차원 선택 (score가 가장 큰 차원)
    top_k_indices = np.argsort(scores)[-top_k:][::-1].tolist()
    top_k_scores  = [float(scores[i]) for i in top_k_indices]

    print(f"  Top-{top_k} dimensions selected (high-low score). Score range: "
          f"[{top_k_scores[-1]:.4f}, {top_k_scores[0]:.4f}]")
    for idx, sc in zip(top_k_indices, top_k_scores):
        print(f"    dim {idx:>4d}  score={sc:.4f}  high={high_mean[idx]:.4f}  low={low_mean[idx]:.4f}")

    # 각 top-k 차원의 unit vector 생성 (d_model,)
    steering_vectors = torch.zeros(top_k, MODEL_HIDDEN_SIZE)
    for i, dim_idx in enumerate(top_k_indices):
        steering_vectors[i, dim_idx] = 1.0  # (K, 4096) one-hot per dimension

    # Score-weighted combined vector
    score_tensor = torch.tensor(top_k_scores, dtype=torch.float32)
    score_weights = score_tensor / score_tensor.sum()
    combined_vector = (steering_vectors * score_weights[:, None]).sum(dim=0)  # (4096,)

    # Mean difference vector (full 4096-d, 전체 차원 활용)
    mean_diff_vector = torch.from_numpy(scores).float()
    mean_diff_norm = mean_diff_vector.norm().item()

    print(f"\n  Combined vector (top-{top_k} weighted): norm={combined_vector.norm().item():.4f}")
    print(f"  Mean diff vector (full 4096-d): norm={mean_diff_norm:.4f}")

    return {
        'trait':            trait,
        'layer':            layer_idx,
        'feature_indices':  top_k_indices,
        'feature_scores':   top_k_scores,
        'high_mean_acts':   high_mean,
        'low_mean_acts':    low_mean,
        'steering_vectors': steering_vectors,
        'combined_vector':  combined_vector,
        'mean_diff_vector': mean_diff_vector,
    }
