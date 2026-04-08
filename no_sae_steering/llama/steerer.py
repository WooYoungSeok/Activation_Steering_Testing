"""
steerer.py
==========
No-SAE Residual Stream Steering + Logit Difference 평가

Steering 공식: residual_output[layer] += sign * c * steering_vector
  sign = +1 (direction='high'), -1 (direction='low')

Hook 위치: model.model.layers[layer] (residual stream output)
"""

import torch
from dataclasses import dataclass
from typing import Dict

from config import LOGIT_PROMPT_TEMPLATE, DEFAULT_STEERING_COEFF, STEERING_LAYER


@dataclass
class SteeringConfig:
    """Residual stream 스티어링 설정"""
    trait: str
    feature_indices: list
    combined_vector: torch.Tensor
    mean_diff_vector: torch.Tensor = None
    coeff: float = DEFAULT_STEERING_COEFF
    layer: int = STEERING_LAYER
    use_mean_diff: bool = False  # True면 mean_diff_vector 사용


class Steerer:
    """
    Llama 모델의 residual stream에 steering 적용 + logit 차이 계산

    apply_steering() 후 get_logit_diff()를 호출하면 steering이 적용된 상태로 평가.
    reset()으로 hook 제거.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self._hooks = []

        self._yes_token_id = self._get_single_token_id("Yes")
        self._no_token_id  = self._get_single_token_id("No")
        print(f"Yes token id: {self._yes_token_id}, No token id: {self._no_token_id}")

    def _get_single_token_id(self, word: str) -> int:
        ids = self.tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 0:
            raise ValueError(f"Cannot tokenize '{word}'")
        if len(ids) > 1:
            print(f"  Warning: '{word}' tokenized to {ids}, using first token {ids[0]}")
        return ids[0]

    def reset(self):
        """등록된 모든 steering hook 제거"""
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def apply_steering(self, config: SteeringConfig, direction: str = 'high'):
        """
        Residual stream에 steering hook 등록

        Args:
            config: SteeringConfig
            direction: 'high' → +coeff, 'low' → -coeff
        """
        self.reset()

        sign = 1.0 if direction == 'high' else -1.0

        # use_mean_diff면 mean_diff_vector 사용, 아니면 combined_vector 사용
        if config.use_mean_diff and config.mean_diff_vector is not None:
            vec = config.mean_diff_vector
        else:
            vec = config.combined_vector

        displacement = (sign * config.coeff * vec).to(
            device=self.device,
            dtype=next(self.model.parameters()).dtype
        )

        layer_module = self.model.model.layers[config.layer]

        def hook_fn(module, input, output):
            # accelerate device_map='auto' 시 output이 tensor 직접 반환
            if isinstance(output, tuple):
                hidden = output[0]
                d = displacement.to(hidden.device)
                new_hidden = hidden + d
                return (new_hidden,) + output[1:]
            else:
                d = displacement.to(output.device)
                return output + d

        handle = layer_module.register_forward_hook(hook_fn)
        self._hooks.append(handle)

    def get_logit_diff(self, statement_text: str) -> float:
        """설문 문항에 대한 logit(Yes) - logit(No) 계산"""
        prompt = LOGIT_PROMPT_TEMPLATE.format(statement=statement_text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]

        logit_yes = logits[self._yes_token_id].item()
        logit_no  = logits[self._no_token_id].item()
        return logit_yes - logit_no
