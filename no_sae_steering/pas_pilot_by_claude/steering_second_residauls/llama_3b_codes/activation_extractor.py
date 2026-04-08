"""
activation_extractor.py
=======================
Residual stream activation 추출 (second residual: attention + MLP 통과 후)

각 transformer block (LlamaDecoderLayer)의 출력에 hook을 걸어
second residual을 추출합니다.

추출 형태: (num_layers, hidden_size) per sample
  - head별 분리 없음 (residual stream 전체)
  - o_proj 이전이 아닌, MLP 이후의 전체 layer 출력
"""

import torch
import numpy as np
from typing import List, Dict, Tuple
from tqdm import tqdm

from config import NORM_EPS


class ActivationExtractor:
    """
    LLaMA 모델에서 residual stream activation 추출

    각 transformer block의 second residual:
      x_{l+1} = x_l + Attn(LN(x_l))   ← first residual
      x_{l+1} = x_{l+1} + MLP(LN(x_{l+1}))  ← second residual (여기서 추출)

    hook 위치: model.model.layers[i] (LlamaDecoderLayer) output[0]
    """

    def __init__(self, model, tokenizer, model_name: str):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.device = next(model.parameters()).device

        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
        self.hidden_size = self.config.hidden_size

        # backward compat: probe_trainer 등에서 참조하는 경우를 위해 유지
        self.num_heads = self.config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads

        self._activations = {}
        self._hooks = []

    def _register_hooks(self):
        """모든 decoder layer에 forward hook 등록"""
        self._clear_hooks()

        for layer_idx in range(self.num_layers):
            decoder_layer = self.model.model.layers[layer_idx]

            def make_hook(idx):
                def hook(module, input, output):
                    # LlamaDecoderLayer output: (hidden_states, ...) tuple
                    if isinstance(output, tuple):
                        hidden = output[0]
                    else:
                        hidden = output
                    # 마지막 토큰, shape: (batch, seq_len, hidden_size) → (hidden_size,)
                    last_token = hidden[:, -1, :].detach().cpu().float()
                    self._activations[idx] = last_token
                return hook

            hook_handle = decoder_layer.register_forward_hook(make_hook(layer_idx))
            self._hooks.append(hook_handle)

    def _clear_hooks(self):
        """등록된 모든 hook 제거"""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._activations = {}

    def extract_activations(
        self,
        prompt: str,
        system_prompt: str = "You are a helpful assistant."
    ) -> np.ndarray:
        """
        단일 프롬프트에 대해 모든 layer의 residual stream activation 추출

        Args:
            prompt: 입력 프롬프트
            system_prompt: 시스템 프롬프트

        Returns:
            shape (num_layers, hidden_size)
        """
        self._register_hooks()

        try:
            if 'llama-3' in self.model_name.lower():
                messages = [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt}
                ]
                raw = self.tokenizer.apply_chat_template(
                    messages, return_tensors="pt", add_generation_prompt=False
                )
                input_ids = raw["input_ids"] if hasattr(raw, "keys") else raw
            else:
                B_INST, E_INST = "[INST]", "[/INST]"
                B_SYS, E_SYS = "<<SYS>>\n", "\n<</SYS>>\n\n"
                formatted = f"{B_INST} {B_SYS}{system_prompt}{E_SYS}{prompt} {E_INST}"
                input_ids = self.tokenizer(formatted, return_tensors="pt").input_ids

            input_ids = input_ids.to(self.device)

            with torch.no_grad():
                _ = self.model(input_ids)

            activations = np.zeros((self.num_layers, self.hidden_size), dtype=np.float32)
            for layer_idx in range(self.num_layers):
                if layer_idx in self._activations:
                    act = self._activations[layer_idx].numpy()
                    if act.ndim == 2:
                        act = act[0]  # batch 차원 제거
                    activations[layer_idx] = act

            return activations

        finally:
            self._clear_hooks()

    def extract_batch(
        self,
        prompts: List[str],
        system_prompt: str = "You are a helpful assistant.",
        show_progress: bool = True
    ) -> np.ndarray:
        """
        여러 프롬프트에 대해 activation 추출

        Returns:
            shape (num_prompts, num_layers, hidden_size)
        """
        all_activations = []
        iterator = tqdm(prompts, desc="Extracting activations") if show_progress else prompts
        for prompt in iterator:
            act = self.extract_activations(prompt, system_prompt)
            all_activations.append(act)
        return np.array(all_activations)


def extract_paired_activations(
    extractor: ActivationExtractor,
    activation_samples,
    show_progress: bool = True
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    ActivationSample 리스트에서 agree/disagree 쌍의 activation 추출

    Returns:
        agree_activations: (n_samples, num_layers, hidden_size)
        disagree_activations: (n_samples, num_layers, hidden_size)
        labels: (n_samples,)
    """
    agree_acts = []
    disagree_acts = []
    labels = []

    iterator = (
        tqdm(activation_samples, desc="Extracting paired activations")
        if show_progress else activation_samples
    )

    for sample in iterator:
        agree_act = extractor.extract_activations(sample.prompt_agree)
        agree_acts.append(agree_act)

        disagree_act = extractor.extract_activations(sample.prompt_disagree)
        disagree_acts.append(disagree_act)

        labels.append(sample.label)

    return (
        np.array(agree_acts),
        np.array(disagree_acts),
        np.array(labels)
    )


def validate_activations(activations: np.ndarray) -> Dict[str, float]:
    """Activation 배열의 유효성 검사"""
    total = activations.size
    finite_count = np.isfinite(activations).sum()
    return {
        'total': total,
        'finite_ratio': finite_count / total,
        'nan_ratio': np.isnan(activations).sum() / total,
        'inf_ratio': np.isinf(activations).sum() / total,
        'mean': float(np.nanmean(activations)),
        'std': float(np.nanstd(activations)),
        'min': float(np.nanmin(activations)),
        'max': float(np.nanmax(activations))
    }


if __name__ == "__main__":
    print("ActivationExtractor (residual stream) module loaded.")
    print("Extracts second residual (after attention + MLP) from each decoder layer.")
    print("Output shape: (num_layers, hidden_size) per sample")
