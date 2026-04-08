"""
feature_finder.py
=================
Activation Steering 벡터 추출 (SAE 없이 residual stream 직접 사용)

방식 (Turner et al. 2023 "Activation Addition"):
  1. high 설명 문장 N개 → layer 15 last-token activation 추출 → mean
  2. low 설명 문장 N개  → layer 15 last-token activation 추출 → mean
  3. steering_vector = mean(high_acts) - mean(low_acts)   shape: (4096,)

SAE 버전과의 차이:
  - SAE encode 없음 → residual stream (4096-dim)에서 바로 계산
  - 벡터 norm이 SAE W_dec (~1.0)보다 훨씬 큼 (수십~수백)
  - coeff는 훨씬 작게 설정 (default 15)
"""

import torch
import numpy as np
from typing import List, Dict
from tqdm import tqdm

from config import STEERING_LAYER, TRAIT_DESCRIPTIONS, TRAITS, TRAIT_NAMES


def extract_layer_activations(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int = STEERING_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    Llama layer_idx 출력의 last-token activation 추출

    Returns:
        shape (N, d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(texts, desc=f"Extracting layer {layer_idx} activations") \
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
            all_acts.append(store['act'][0])  # (4096,)

    return torch.stack(all_acts, dim=0)  # (N, 4096)


def find_steering_vector(
    model,
    tokenizer,
    trait: str,
    device: str = 'cuda',
    show_progress: bool = True
) -> Dict:
    """
    Trait별 activation steering 벡터 계산

    steering_vector = mean(high_acts) - mean(low_acts)

    Returns:
        {
          'trait': str,
          'steering_vector': Tensor (4096,),   # raw difference
          'steering_vector_norm': float,        # L2 norm (참고용)
          'high_mean': Tensor (4096,),
          'low_mean': Tensor (4096,),
          'n_high': int,
          'n_low': int,
          'top_dims': List[int],               # 절댓값 차이 상위 20개 차원 인덱스
          'top_dim_diffs': List[float],         # 해당 차원의 차이값
        }
    """
    trait_name = TRAIT_NAMES[trait]
    print(f"\n[{trait_name}] Computing activation steering vector...")

    high_texts = TRAIT_DESCRIPTIONS[(trait, 'high')]
    low_texts  = TRAIT_DESCRIPTIONS[(trait, 'low')]
    print(f"  High descriptions: {len(high_texts)}, Low descriptions: {len(low_texts)}")

    high_acts = extract_layer_activations(
        model, tokenizer, high_texts, device=device, show_progress=show_progress
    )  # (N_high, 4096)
    low_acts = extract_layer_activations(
        model, tokenizer, low_texts, device=device, show_progress=show_progress
    )  # (N_low, 4096)

    high_mean = high_acts.mean(dim=0)  # (4096,)
    low_mean  = low_acts.mean(dim=0)   # (4096,)

    steering_vector = high_mean - low_mean  # (4096,)
    norm = steering_vector.norm().item()

    # 차이가 큰 상위 20개 차원 (참고용)
    abs_diff = steering_vector.abs().numpy()
    top_k = 20
    top_dims = np.argsort(abs_diff)[-top_k:][::-1].tolist()
    top_dim_diffs = [float(steering_vector[i].item()) for i in top_dims]

    print(f"  Steering vector norm: {norm:.4f}")
    print(f"  Top-3 dims (largest |diff|): "
          f"{[(top_dims[i], f'{top_dim_diffs[i]:+.4f}') for i in range(3)]}")

    return {
        'trait':               trait,
        'steering_vector':     steering_vector,
        'steering_vector_norm': norm,
        'high_mean':           high_mean,
        'low_mean':            low_mean,
        'n_high':              len(high_texts),
        'n_low':               len(low_texts),
        'top_dims':            top_dims,
        'top_dim_diffs':       top_dim_diffs,
    }


def find_all_traits(model, tokenizer, traits=None, device='cuda') -> Dict[str, Dict]:
    if traits is None:
        traits = TRAITS
    results = {}
    for trait in traits:
        results[trait] = find_steering_vector(model, tokenizer, trait, device=device)
    return results
