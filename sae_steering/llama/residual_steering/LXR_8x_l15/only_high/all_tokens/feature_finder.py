"""
feature_finder.py
=================
LlamaScope SAE Feature 탐색 (only_high 버전)

High activation: questionnaire_items_gpt4o_responses_se_high_*.json의
  (question_form, response) QA 쌍을 conversation으로 forward →
  assistant response 마지막 토큰의 residual activation 추출

Low activation: TRAIT_DESCRIPTIONS[(trait, 'low')] 그대로 사용 (user turn만)

Step:
1. High: [user: question_form, assistant: response] → last token activation
   Low: [user: low_text] + generation_prompt → last token activation
2. SAE encode() → feature activation 벡터 (32768-dim)
3. score[i] = mean(acts_high[:,i]) - mean(acts_low[:,i])
4. Top-K feature 선택 → steering vector = W_dec[feature_idx]
"""

import json
import os
import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
from sae_lens import SAE

from config import (
    SAE_LAYER, TOP_K_FEATURES, TRAIT_DESCRIPTIONS,
    TRAITS, TRAIT_NAMES, MODEL_HIDDEN_SIZE, SAE_D_SAE,
    MAX_FEATURE_DENSITY, DENSITY_FILE, SCRIPT_DIR
)

# QA JSON 파일 경로
QA_JSON_FILES = {
    'se': [
        os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_responses_se_high_1.json'),
        os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_responses_se_high_2.json'),
        os.path.join(SCRIPT_DIR, 'questionnaire_items_gpt4o_responses_se_high_3.json'),
    ]
}


def load_qa_pairs(trait: str) -> List[Tuple[str, str]]:
    """
    JSON 파일에서 (question_form, response) 쌍 로드

    Returns:
        [(question_form, response), ...]
    """
    if trait not in QA_JSON_FILES:
        return []

    pairs = []
    for path in QA_JSON_FILES[trait]:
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
    print(f"  Loaded {len(pairs)} QA pairs for trait '{trait}'")
    return pairs


def extract_layer_activations_from_qa(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    layer_idx: int = SAE_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    [user: question_form, assistant: response] conversation을 forward하고
    모든 토큰의 residual activation을 평균내서 추출

    Returns:
        activations: shape (len(qa_pairs), d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(qa_pairs, desc=f"Extracting layer {layer_idx} activations (QA, all tokens)") \
               if show_progress else qa_pairs

    for question, response in iterator:
        messages = [
            {"role": "user",      "content": question},
            {"role": "assistant", "content": response},
        ]
        # add_generation_prompt=False: assistant 응답까지 포함된 상태로 포맷
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=False
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        store = {}

        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            store['act'] = hidden[0].detach().cpu().float()  # (seq_len, d_model)

        handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if 'act' in store:
            all_acts.append(store['act'].mean(dim=0))  # (d_model,)

    return torch.stack(all_acts, dim=0)  # (N, 4096)


def extract_layer_activations(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int = SAE_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    [user: text] + generation_prompt → 모든 토큰 activation 평균 추출

    Returns:
        activations: shape (len(texts), d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(texts, desc=f"Extracting layer {layer_idx} activations (all tokens)") \
               if show_progress else texts

    for text in iterator:
        messages = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        store = {}

        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            store['act'] = hidden[0].detach().cpu().float()  # (seq_len, d_model)

        handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if 'act' in store:
            all_acts.append(store['act'].mean(dim=0))  # (d_model,)

    return torch.stack(all_acts, dim=0)  # (N, 4096)


def compute_feature_activations(sae: SAE, activations: torch.Tensor) -> torch.Tensor:
    """
    Residual stream activation → SAE feature activation

    Returns:
        feature_acts: shape (N, d_sae=32768)
    """
    sae_dtype = sae.W_enc.dtype
    sae_device = sae.W_enc.device
    acts = activations.to(device=sae_device, dtype=sae_dtype)

    with torch.no_grad():
        feature_acts = sae.encode(acts)

    if isinstance(feature_acts, tuple):
        feature_acts = feature_acts[0]

    return feature_acts.float().cpu()


def find_discriminating_features(
    model,
    tokenizer,
    sae: SAE,
    trait: str,
    top_k: int = TOP_K_FEATURES,
    device: str = 'cuda',
    show_progress: bool = True
) -> Dict:
    """
    Trait에 대해 high/low를 판별하는 SAE feature 탐색

    Returns:
        {trait, feature_indices, feature_scores, high_mean_acts,
         low_mean_acts, steering_vectors, combined_vector}
    """
    trait_name = TRAIT_NAMES[trait]
    print(f"\n[{trait_name}] Finding discriminating SAE features...")

    # High: QA 쌍 사용 (가능한 경우), 없으면 TRAIT_DESCRIPTIONS fallback
    qa_pairs = load_qa_pairs(trait)
    if qa_pairs:
        print(f"  High source: QA pairs ({len(qa_pairs)} items)")
        high_acts = extract_layer_activations_from_qa(model, tokenizer, qa_pairs,
                                                      device=device, show_progress=show_progress)
    else:
        high_texts = TRAIT_DESCRIPTIONS[(trait, 'high')]
        print(f"  High source: TRAIT_DESCRIPTIONS ({len(high_texts)} items, fallback)")
        high_acts = extract_layer_activations(model, tokenizer, high_texts,
                                              device=device, show_progress=show_progress)

    print(f"  Encoding through SAE...")
    high_feat = compute_feature_activations(sae, high_acts)  # (N_high, 32768)

    # only_high: score = high_mean_act만 사용 (low 비교 없음)
    high_mean = high_feat.mean(dim=0).numpy()  # (32768,)
    scores = high_mean

    # Density 필터: density <= MAX_FEATURE_DENSITY인 feature만 후보로 사용
    density_data = np.load(DENSITY_FILE)
    densities = density_data['density']
    low_density_mask = densities <= MAX_FEATURE_DENSITY
    n_candidates = low_density_mask.sum()
    print(f"  Density filter: density <= {MAX_FEATURE_DENSITY} → {n_candidates}/{len(densities)} candidates")

    # 고밀도 feature의 score를 -inf로 설정하여 선택에서 제외
    filtered_scores = scores.copy()
    filtered_scores[~low_density_mask] = -np.inf

    top_k_indices = np.argsort(filtered_scores)[-top_k:][::-1].tolist()
    top_k_scores  = [float(scores[i]) for i in top_k_indices]

    print(f"  Top-{top_k} features selected (high-only score, low-density). Score range: "
          f"[{top_k_scores[-1]:.4f}, {top_k_scores[0]:.4f}]")
    for idx, sc in zip(top_k_indices, top_k_scores):
        print(f"    feature {idx:>5d}  score={sc:.4f}  density={densities[idx]:.6f}")

    sae_device = sae.W_dec.device
    indices_tensor = torch.tensor(top_k_indices, dtype=torch.long, device=sae_device)
    steering_vectors = sae.W_dec[indices_tensor].detach().clone().float().cpu()  # (K, 4096)

    # Score-weighted combined vector
    score_tensor = torch.tensor(top_k_scores, dtype=torch.float32)
    score_weights = score_tensor / score_tensor.sum()
    combined_vector = (steering_vectors * score_weights[:, None]).sum(dim=0)  # (4096,)

    return {
        'trait':            trait,
        'feature_indices':  top_k_indices,
        'feature_scores':   top_k_scores,
        'high_mean_acts':   high_mean,
        'steering_vectors': steering_vectors,
        'combined_vector':  combined_vector,
    }


def find_all_traits(model, tokenizer, sae, traits=None, top_k=TOP_K_FEATURES, device='cuda'):
    if traits is None:
        traits = TRAITS
    results = {}
    for trait in traits:
        results[trait] = find_discriminating_features(
            model, tokenizer, sae, trait, top_k=top_k, device=device
        )
    return results
