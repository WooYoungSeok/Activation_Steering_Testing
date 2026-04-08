"""
feature_finder.py
=================
LlamaScope SAE Feature 탐색
(find_high_feature/feature_finder.py의 Llama 버전)

Step:
1. Trait별 high/low 설명 문장 → Llama layer 15 residual stream activation 추출
2. SAE encode() → feature activation 벡터 (32768-dim)
3. score[i] = mean(acts_high[:,i]) - mean(acts_low[:,i])
4. Top-K feature 선택 → steering vector = W_dec[feature_idx]
"""

import torch
import numpy as np
from typing import List, Dict
from tqdm import tqdm
from sae_lens import SAE

from config import (
    SAE_LAYER, TOP_K_FEATURES, TRAIT_DESCRIPTIONS,
    TRAITS, TRAIT_NAMES, MODEL_HIDDEN_SIZE, SAE_D_SAE,
    MAX_FEATURE_DENSITY, DENSITY_FILE
)


def extract_layer_activations(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int = SAE_LAYER,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    Llama 모델의 특정 layer 출력에서 last token activation 추출

    Returns:
        activations: shape (len(texts), d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(texts, desc=f"Extracting layer {layer_idx} activations") \
               if show_progress else texts

    for text in iterator:
        # Llama IT chat template 적용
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

    high_texts = TRAIT_DESCRIPTIONS[(trait, 'high')]
    low_texts  = TRAIT_DESCRIPTIONS[(trait, 'low')]
    print(f"  High descriptions: {len(high_texts)}, Low descriptions: {len(low_texts)}")

    high_acts = extract_layer_activations(model, tokenizer, high_texts,
                                          device=device, show_progress=show_progress)
    low_acts  = extract_layer_activations(model, tokenizer, low_texts,
                                          device=device, show_progress=show_progress)

    print(f"  Encoding through SAE...")
    high_feat = compute_feature_activations(sae, high_acts)  # (N_high, 32768)
    low_feat  = compute_feature_activations(sae, low_acts)   # (N_low,  32768)

    high_mean = high_feat.mean(dim=0).numpy()  # (32768,)
    low_mean  = low_feat.mean(dim=0).numpy()

    scores = high_mean - low_mean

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

    print(f"  Top-{top_k} features selected (low-density only). Score range: "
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
        'low_mean_acts':    low_mean,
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
