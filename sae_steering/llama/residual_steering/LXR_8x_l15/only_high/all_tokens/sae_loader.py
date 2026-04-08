"""
sae_loader.py
=============
LlamaScope SAE 로드 (SAELens 사용)

LlamaScope: Llama 3.1 8B용 SAE (fnlp/Llama-Scope)
W_dec shape: (d_sae, d_model) = (32768, 4096)

SAELens release 확인:
    from sae_lens.pretrained_saes import get_pretrained_saes_config
    cfg = get_pretrained_saes_config()
    # 'llama' 포함 release 확인
    [k for k in cfg.keys() if 'llama' in k.lower()]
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
    LlamaScope SAE 로드

    Returns:
        (sae, cfg_dict)
        sae.W_dec shape: (SAE_D_SAE, MODEL_HIDDEN_SIZE) = (32768, 4096)
        sae.encode(x) : x shape (..., d_model) -> feature_acts shape (..., d_sae)
    """
    print(f"Loading SAE: {release} / {sae_id}")
    sae, cfg_dict, _log_sparsities = SAE.from_pretrained(
        release=release,
        sae_id=sae_id,
        device=device
    )
    sae.eval()

    w_dec = sae.W_dec
    assert w_dec.shape == (SAE_D_SAE, MODEL_HIDDEN_SIZE), (
        f"W_dec shape mismatch: expected ({SAE_D_SAE}, {MODEL_HIDDEN_SIZE}), "
        f"got {tuple(w_dec.shape)}"
    )
    print(f"  SAE loaded: W_dec {tuple(w_dec.shape)}, dtype={w_dec.dtype}")

    return sae, cfg_dict


def get_feature_vectors(sae: SAE, feature_indices: List[int]) -> torch.Tensor:
    """선택된 feature들의 decoder 벡터 추출 → shape (K, 4096)"""
    indices = torch.tensor(feature_indices, dtype=torch.long, device=sae.W_dec.device)
    return sae.W_dec[indices].detach().clone()


def get_combined_steering_vector(sae: SAE, feature_indices: List[int]) -> torch.Tensor:
    """top-K feature decoder 벡터의 합 → shape (4096,)"""
    vecs = get_feature_vectors(sae, feature_indices)
    return vecs.sum(dim=0)


if __name__ == '__main__':
    print("Testing SAE loader...")
    sae, cfg = load_sae(device='cpu')
    print(f"cfg keys: {list(cfg.keys())[:5]}")
    vec = get_combined_steering_vector(sae, [0, 1, 2])
    print(f"Combined vector shape: {vec.shape}")
