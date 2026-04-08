"""
feature_finder.py
=================
SAE Feature 탐색 (논문 arXiv 2410.10863 방법론)

Step:
1. Trait별 high/low 설명 문장 → Gemma layer 12 residual stream activation 추출
2. SAE encode() → feature activation 벡터 (16384-dim)
3. score[i] = mean(acts_high[:,i]) - mean(acts_low[:,i])
4. Top-K feature 선택 → steering vector = W_dec[feature_idx]

Hook 패턴: activation_extractor.py와 동일 (HuggingFace forward hook)
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm
from sae_lens import SAE

from config import (
    SAE_LAYER, TOP_K_FEATURES, TRAIT_DESCRIPTIONS,
    TRAITS, TRAIT_NAMES, MODEL_HIDDEN_SIZE, SAE_D_SAE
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
    Gemma 모델의 특정 layer 출력에서 last token activation 추출

    Args:
        model: Gemma AutoModelForCausalLM
        tokenizer: Gemma AutoTokenizer
        texts: 입력 텍스트 목록
        layer_idx: hook 위치 (default: SAE_LAYER=12)

    Returns:
        activations: shape (len(texts), d_model), dtype=float32
    """
    model.eval()
    all_acts = []

    iterator = tqdm(texts, desc=f"Extracting layer {layer_idx} activations") if show_progress else texts

    for text in iterator:
        # Gemma IT chat template 적용
        # add_generation_prompt=True: 모델이 응답 직전 상태의 representation 추출
        # (user 발화를 처리하고 assistant turn이 막 열린 상태)
        messages = [{"role": "user", "content": text}]
        formatted = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        input_ids = tokenizer(formatted, return_tensors="pt").input_ids.to(device)

        store = {}

        def hook_fn(module, input, output):
            # Gemma2DecoderLayer: output은 tuple (hidden_states, ...)
            hidden = output[0] if isinstance(output, tuple) else output
            # last token: (batch, seq_len, hidden_size) → (hidden_size,)
            store['act'] = hidden[:, -1, :].detach().cpu().float()

        handle = model.model.layers[layer_idx].register_forward_hook(hook_fn)
        try:
            with torch.no_grad():
                model(input_ids)
        finally:
            handle.remove()

        if 'act' in store:
            all_acts.append(store['act'][0])  # batch 차원 제거: (hidden_size,)

    return torch.stack(all_acts, dim=0)  # (N, d_model)


def compute_feature_activations(
    sae: SAE,
    activations: torch.Tensor
) -> torch.Tensor:
    """
    Residual stream activation → SAE feature activation

    Args:
        sae: 로드된 SAE
        activations: shape (N, d_model), dtype=float32

    Returns:
        feature_acts: shape (N, d_sae), 음수 불가 (ReLU/JumpReLU)
    """
    # dtype을 SAE weight와 맞춤
    sae_dtype = sae.W_enc.dtype
    sae_device = sae.W_enc.device
    acts = activations.to(device=sae_device, dtype=sae_dtype)

    with torch.no_grad():
        feature_acts = sae.encode(acts)

    # 일부 SAE 아키텍처(GatedSAE 등)는 encode가 tuple 반환
    # Gemma Scope는 JumpReLU이므로 보통 tensor이지만 안전하게 처리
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

    Args:
        model: Gemma 모델
        tokenizer: Gemma 토크나이저
        sae: Gemma Scope SAE
        trait: 'se', 'im', 'as'
        top_k: 선택할 feature 수

    Returns:
        {
            'trait': str,
            'feature_indices': List[int],       # top-K 인덱스
            'feature_scores': List[float],       # discrimination score
            'high_mean_acts': np.ndarray,        # (d_sae,) high trait feature 평균 활성화
            'low_mean_acts': np.ndarray,         # (d_sae,) low trait feature 평균 활성화
            'steering_vectors': torch.Tensor,    # (top_k, d_model) decoder 벡터들
            'combined_vector': torch.Tensor,     # (d_model,) 합산 벡터
        }
    """
    trait_name = TRAIT_NAMES[trait]
    print(f"\n[{trait_name}] Finding discriminating SAE features...")

    high_texts = TRAIT_DESCRIPTIONS[(trait, 'high')]
    low_texts  = TRAIT_DESCRIPTIONS[(trait, 'low')]

    print(f"  High descriptions: {len(high_texts)}, Low descriptions: {len(low_texts)}")

    # Layer activation 추출
    high_acts = extract_layer_activations(model, tokenizer, high_texts, device=device,
                                           show_progress=show_progress)
    low_acts  = extract_layer_activations(model, tokenizer, low_texts, device=device,
                                           show_progress=show_progress)
    # shape: (N, 2304)

    # SAE encode
    print(f"  Encoding through SAE...")
    high_feat = compute_feature_activations(sae, high_acts)  # (N_high, 16384)
    low_feat  = compute_feature_activations(sae, low_acts)   # (N_low,  16384)

    # Discrimination scores
    high_mean = high_feat.mean(dim=0).numpy()  # (16384,)
    low_mean  = low_feat.mean(dim=0).numpy()   # (16384,)

    sae_device = sae.W_dec.device

    def _top_k_features(scores: np.ndarray) -> tuple:
        """score 상위 top_k 인덱스, 점수, steering_vectors, combined_vector 반환"""
        indices = np.argsort(scores)[-top_k:][::-1].tolist()
        feat_scores = [float(scores[i]) for i in indices]
        t = torch.tensor(indices, dtype=torch.long, device=sae_device)
        vecs = sae.W_dec[t].detach().clone().float().cpu()  # (K, d_model)
        weights = torch.tensor(feat_scores, dtype=torch.float32)
        weights = weights / weights.sum()
        combined = (vecs * weights[:, None]).sum(dim=0)     # (d_model,)
        return indices, feat_scores, vecs, combined

    # High features: activated more when trait is HIGH
    scores_high = high_mean - low_mean
    high_indices, high_scores, high_vecs, high_combined = _top_k_features(scores_high)

    # Low features: activated more when trait is LOW (대칭 방향)
    scores_low = low_mean - high_mean
    low_indices, low_scores, low_vecs, low_combined = _top_k_features(scores_low)

    print(f"  High features Top-{top_k} score range: [{high_scores[-1]:.4f}, {high_scores[0]:.4f}]")
    print(f"  Low  features Top-{top_k} score range: [{low_scores[-1]:.4f}, {low_scores[0]:.4f}]")

    return {
        'trait':               trait,
        # High-trait features
        'feature_indices':     high_indices,
        'feature_scores':      high_scores,
        'steering_vectors':    high_vecs,
        'combined_vector':     high_combined,
        # Low-trait features (symmetric)
        'low_feature_indices': low_indices,
        'low_feature_scores':  low_scores,
        'low_steering_vectors': low_vecs,
        'low_combined_vector': low_combined,
        # Raw stats
        'high_mean_acts':      high_mean,
        'low_mean_acts':       low_mean,
    }


def find_all_traits(
    model,
    tokenizer,
    sae: SAE,
    traits: List[str] = None,
    top_k: int = TOP_K_FEATURES,
    device: str = 'cuda'
) -> Dict[str, Dict]:
    """
    모든 trait에 대해 discriminating feature 탐색

    Returns:
        {trait: find_discriminating_features() 결과}
    """
    if traits is None:
        traits = TRAITS

    results = {}
    for trait in traits:
        results[trait] = find_discriminating_features(
            model, tokenizer, sae, trait, top_k=top_k, device=device
        )
    return results


if __name__ == '__main__':
    print("feature_finder module loaded.")
    print(f"Traits: {TRAITS}")
    print(f"Descriptions per trait×level: {len(TRAIT_DESCRIPTIONS[('se','high')])}")
