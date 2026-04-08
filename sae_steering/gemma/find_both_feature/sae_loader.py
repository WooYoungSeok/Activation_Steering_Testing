"""
sae_loader.py
=============
Gemma Scope SAE 로드 (SAELens 사용)

SAE.from_pretrained()는 (sae, cfg_dict, log_sparsities) 3-tuple을 반환한다.
W_dec shape: (d_sae, d_model) = (16384, 2304)
feature i의 steering vector = W_dec[i], shape (2304,)
"""

import torch
from typing import List, Tuple, Dict
from sae_lens import SAE

from config import SAE_RELEASE, SAE_ID, SAE_D_SAE, MODEL_HIDDEN_SIZE


def load_sae(
    release: str = SAE_RELEASE,
    sae_id: str = SAE_ID,
    device: str = 'cuda'
) -> Tuple[SAE, Dict]:
    """
    Gemma Scope SAE 로드

    Returns:
        (sae, cfg_dict)
        sae.W_dec shape: (SAE_D_SAE, MODEL_HIDDEN_SIZE) = (16384, 2304)
        sae.encode(x) : x shape (..., d_model) -> feature_acts shape (..., d_sae)
    """
    print(f"Loading SAE: {release} / {sae_id}")
    sae, cfg_dict, _log_sparsities = SAE.from_pretrained(
        release=release,
        sae_id=sae_id,
        device=device
    )
    sae.eval()

    # shape 검증
    w_dec = sae.W_dec
    assert w_dec.shape == (SAE_D_SAE, MODEL_HIDDEN_SIZE), (
        f"W_dec shape mismatch: expected ({SAE_D_SAE}, {MODEL_HIDDEN_SIZE}), "
        f"got {tuple(w_dec.shape)}"
    )
    print(f"  SAE loaded: W_dec {tuple(w_dec.shape)}, dtype={w_dec.dtype}")

    return sae, cfg_dict


def get_feature_vectors(
    sae: SAE,
    feature_indices: List[int]
) -> torch.Tensor:
    """
    선택된 feature들의 decoder 벡터 추출

    Args:
        sae: 로드된 SAE
        feature_indices: 추출할 feature 인덱스 목록

    Returns:
        shape (len(feature_indices), d_model) = (K, 2304)
    """
    indices = torch.tensor(feature_indices, dtype=torch.long, device=sae.W_dec.device)
    return sae.W_dec[indices].detach().clone()


def get_combined_steering_vector(
    sae: SAE,
    feature_indices: List[int]
) -> torch.Tensor:
    """
    top-K feature decoder 벡터의 합 (combined steering vector)

    Returns:
        shape (d_model,) = (2304,)
    """
    vecs = get_feature_vectors(sae, feature_indices)
    return vecs.sum(dim=0)


if __name__ == '__main__':
    print("Testing SAE loader...")
    sae, cfg = load_sae(device='cpu')
    print(f"cfg keys: {list(cfg.keys())[:5]}")
    vec = get_combined_steering_vector(sae, [0, 1, 2])
    print(f"Combined vector shape: {vec.shape}")
