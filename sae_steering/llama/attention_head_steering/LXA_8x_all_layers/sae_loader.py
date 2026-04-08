"""
sae_loader.py
=============
LlamaScope SAE 로드 (SAELens 사용) - 전 layer 지원

layer별로 SAE를 로드하고 캐싱.
SAE ID 형식: l{layer}a_8x (예: l0a_8x, l15a_8x, l31a_8x)
"""

import torch
from typing import List, Tuple, Dict, Optional
from sae_lens import SAE

from config import SAE_RELEASE, SAE_D_SAE, MODEL_HIDDEN_SIZE, get_sae_id


# layer별 SAE 캐시 (메모리 절약을 위해 필요시만 로드)
_sae_cache: Dict[int, SAE] = {}


def load_sae(
    layer: int,
    release: str = SAE_RELEASE,
    device: str = 'cuda',
    use_cache: bool = True
) -> Tuple[SAE, Dict]:
    """
    특정 layer의 LlamaScope attention SAE 로드

    Args:
        layer: layer 번호 (0~31)
        release: SAELens release 이름
        device: 로드할 디바이스
        use_cache: True면 캐시된 SAE 재사용

    Returns:
        (sae, cfg_dict)
    """
    if use_cache and layer in _sae_cache:
        return _sae_cache[layer], {}

    sae_id = get_sae_id(layer)
    print(f"Loading SAE: {release} / {sae_id} (layer {layer})")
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

    if use_cache:
        _sae_cache[layer] = sae

    return sae, cfg_dict


def unload_sae(layer: int):
    """캐시에서 SAE 제거 (메모리 해제)"""
    if layer in _sae_cache:
        del _sae_cache[layer]
        torch.cuda.empty_cache()


def unload_all():
    """모든 캐시된 SAE 제거"""
    _sae_cache.clear()
    torch.cuda.empty_cache()


def get_feature_vectors(sae: SAE, feature_indices: List[int]) -> torch.Tensor:
    """선택된 feature들의 decoder 벡터 추출 → shape (K, 4096)"""
    indices = torch.tensor(feature_indices, dtype=torch.long, device=sae.W_dec.device)
    return sae.W_dec[indices].detach().clone()


if __name__ == '__main__':
    print("Testing SAE loader (layer 15)...")
    sae, cfg = load_sae(layer=15, device='cpu')
    print(f"cfg keys: {list(cfg.keys())[:5]}")
    vec = get_feature_vectors(sae, [0, 1, 2])
    print(f"Feature vectors shape: {vec.shape}")
