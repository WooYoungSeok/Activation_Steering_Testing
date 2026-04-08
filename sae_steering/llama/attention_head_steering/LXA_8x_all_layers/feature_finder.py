"""
feature_finder.py
=================
LlamaScope SAE Feature 탐색 (전 layer attention output)

Step:
1. 모든 layer (0~31)에서 attention output activation 추출
2. 각 layer의 SAE로 encode → feature activation
3. score[i] = mean(acts_high[:,i]) - mean(acts_low[:,i])
4. 전 layer에서 Top-K feature 선택 → (layer, feature_idx) 쌍으로 관리
"""

import torch
import numpy as np
import os
from typing import List, Dict, Optional
from tqdm import tqdm
from sae_lens import SAE

from config import (
    SAE_LAYERS, TOP_K_FEATURES, TRAIT_DESCRIPTIONS,
    TRAITS, TRAIT_NAMES, MODEL_HIDDEN_SIZE, SAE_D_SAE,
    MAX_FEATURE_DENSITY, get_density_file
)


def extract_layer_activations(
    model,
    tokenizer,
    texts: List[str],
    layer_idx: int,
    device: str = 'cuda',
    show_progress: bool = True
) -> torch.Tensor:
    """
    Llama 모델의 특정 layer attention output에서 last token activation 추출

    Returns:
        activations: shape (len(texts), d_model=4096), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(texts, desc=f"  Layer {layer_idx:>2d} attn activations") \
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
            attn_out = output[0]
            store['act'] = attn_out[:, -1, :].detach().cpu().float()

        handle = model.model.layers[layer_idx].self_attn.register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if 'act' in store:
            all_acts.append(store['act'][0])

    return torch.stack(all_acts, dim=0)  # (N, 4096)


def extract_all_layers_activations(
    model,
    tokenizer,
    texts: List[str],
    layers: List[int],
    device: str = 'cuda',
) -> Dict[int, torch.Tensor]:
    """
    모든 지정 layer에서 한 번의 forward pass로 attention output 추출

    Returns:
        {layer_idx: (N, 4096) tensor}
    """
    model.eval()
    n_texts = len(texts)

    # layer별 저장소 초기화
    all_acts = {l: [] for l in layers}

    for i, text in enumerate(tqdm(texts, desc="Extracting all layers")):
        messages = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        stores = {}
        handles = []

        for layer_idx in layers:
            stores[layer_idx] = {}

            def make_hook(lid, st):
                def hook_fn(module, input, output):
                    st[lid] = output[0][:, -1, :].detach().cpu().float()
                return hook_fn

            h = model.model.layers[layer_idx].self_attn.register_forward_hook(
                make_hook(layer_idx, stores)
            )
            handles.append(h)

        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for h in handles:
                h.remove()

        for layer_idx in layers:
            if layer_idx in stores and layer_idx in stores[layer_idx].__class__.__mro__[0].__dict__:
                pass
            # stores 딕셔너리에서 직접 가져오기
            if layer_idx in stores:
                all_acts[layer_idx].append(stores[layer_idx][0])

    return {l: torch.stack(acts, dim=0) for l, acts in all_acts.items() if acts}


def extract_all_layers_activations_v2(
    model,
    tokenizer,
    texts: List[str],
    layers: List[int],
    device: str = 'cuda',
) -> Dict[int, torch.Tensor]:
    """
    모든 지정 layer에서 한 번의 forward pass로 attention output 추출 (간결 버전)

    Returns:
        {layer_idx: (N, 4096) tensor}
    """
    model.eval()
    all_acts = {l: [] for l in layers}

    for text in tqdm(texts, desc="Extracting all layers"):
        messages = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        captured = {}
        handles = []

        for layer_idx in layers:
            def make_hook(lid):
                def hook_fn(module, input, output):
                    captured[lid] = output[0][:, -1, :].detach().cpu().float()
                return hook_fn
            h = model.model.layers[layer_idx].self_attn.register_forward_hook(make_hook(layer_idx))
            handles.append(h)

        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            for h in handles:
                h.remove()

        for layer_idx in layers:
            if layer_idx in captured:
                all_acts[layer_idx].append(captured[layer_idx][0])

    return {l: torch.stack(acts, dim=0) for l, acts in all_acts.items() if acts}


def compute_feature_activations(sae: SAE, activations: torch.Tensor) -> torch.Tensor:
    """
    Attention output activation → SAE feature activation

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
    trait: str,
    layers: Optional[List[int]] = None,
    top_k: int = TOP_K_FEATURES,
    device: str = 'cuda',
    show_progress: bool = True
) -> Dict:
    """
    전 layer에서 trait high/low를 판별하는 SAE feature 탐색

    각 feature는 (layer, feature_index)로 식별.
    전 layer의 score를 모아 global top-K 선택.

    Returns:
        {trait, features: [{layer, index, score, high_mean_act, low_mean_act, density}, ...],
         steering_vectors: {layer: (4096,)}, combined_info: ...}
    """
    from sae_loader import load_sae, unload_sae

    if layers is None:
        layers = SAE_LAYERS

    trait_name = TRAIT_NAMES[trait]
    print(f"\n[{trait_name}] Finding discriminating SAE features across {len(layers)} layers...")

    high_texts = TRAIT_DESCRIPTIONS[(trait, 'high')]
    low_texts  = TRAIT_DESCRIPTIONS[(trait, 'low')]
    print(f"  High descriptions: {len(high_texts)}, Low descriptions: {len(low_texts)}")

    # 모든 layer에서 한 번에 activation 추출 (1 forward pass per text)
    print(f"  Extracting attention activations from {len(layers)} layers...")
    high_acts_all = extract_all_layers_activations_v2(
        model, tokenizer, high_texts, layers, device=device
    )
    low_acts_all = extract_all_layers_activations_v2(
        model, tokenizer, low_texts, layers, device=device
    )

    # 전 layer에서 feature score 계산
    all_candidates = []  # (score, layer, feature_idx, high_mean, low_mean, density)

    for layer_idx in tqdm(layers, desc="  Processing layers"):
        if layer_idx not in high_acts_all or layer_idx not in low_acts_all:
            continue

        # 이 layer의 SAE 로드
        sae, _ = load_sae(layer_idx, device=device, use_cache=False)

        high_feat = compute_feature_activations(sae, high_acts_all[layer_idx])
        low_feat  = compute_feature_activations(sae, low_acts_all[layer_idx])

        high_mean = high_feat.mean(dim=0).numpy()
        low_mean  = low_feat.mean(dim=0).numpy()
        scores = high_mean - low_mean

        # Density 필터 적용
        density_file = get_density_file(layer_idx)
        if os.path.exists(density_file):
            density_data = np.load(density_file)
            densities = density_data['density']
        else:
            # density 파일 없으면 필터링 안 함 (경고)
            print(f"    WARNING: density file not found for layer {layer_idx}, skipping density filter")
            densities = np.zeros(SAE_D_SAE)

        for feat_idx in range(SAE_D_SAE):
            d = densities[feat_idx]
            if d > MAX_FEATURE_DENSITY:
                continue
            s = scores[feat_idx]
            if s <= 0:
                continue
            all_candidates.append((
                s, layer_idx, feat_idx,
                float(high_mean[feat_idx]), float(low_mean[feat_idx]), float(d)
            ))

        # 메모리 해제
        del sae
        torch.cuda.empty_cache()

    # Global top-K 선택
    all_candidates.sort(key=lambda x: x[0], reverse=True)
    top_features = all_candidates[:top_k]

    print(f"\n  Global Top-{top_k} features across all layers:")
    print(f"  {'Rank':>4s}  {'Layer':>5s}  {'Feature':>8s}  {'Score':>8s}  {'Density':>8s}  {'High':>8s}  {'Low':>8s}")
    for rank, (sc, lay, fidx, hm, lm, dens) in enumerate(top_features, 1):
        print(f"  {rank:>4d}  L{lay:>4d}  {fidx:>8d}  {sc:>8.4f}  {dens:>8.6f}  {hm:>8.4f}  {lm:>8.4f}")

    # layer별 steering vector 생성
    features_by_layer: Dict[int, List] = {}
    for sc, lay, fidx, hm, lm, dens in top_features:
        if lay not in features_by_layer:
            features_by_layer[lay] = []
        features_by_layer[lay].append((fidx, sc))

    steering_vectors_by_layer = {}
    for lay, feat_list in features_by_layer.items():
        sae, _ = load_sae(lay, device=device, use_cache=False)
        indices = [f[0] for f in feat_list]
        scores_list = [f[1] for f in feat_list]
        indices_tensor = torch.tensor(indices, dtype=torch.long, device=sae.W_dec.device)
        vecs = sae.W_dec[indices_tensor].detach().clone().float().cpu()
        score_tensor = torch.tensor(scores_list, dtype=torch.float32)
        score_weights = score_tensor / score_tensor.sum()
        combined = (vecs * score_weights[:, None]).sum(dim=0)
        steering_vectors_by_layer[lay] = combined
        del sae
        torch.cuda.empty_cache()

    return {
        'trait': trait,
        'features': [
            {
                'layer': lay, 'index': fidx, 'score': sc,
                'high_mean_act': hm, 'low_mean_act': lm, 'density': dens
            }
            for sc, lay, fidx, hm, lm, dens in top_features
        ],
        'steering_vectors_by_layer': steering_vectors_by_layer,
    }


def find_all_traits(model, tokenizer, traits=None, layers=None, top_k=TOP_K_FEATURES, device='cuda'):
    if traits is None:
        traits = TRAITS
    results = {}
    for trait in traits:
        results[trait] = find_discriminating_features(
            model, tokenizer, trait, layers=layers, top_k=top_k, device=device
        )
    return results
