"""
sae_steerer.py
==============
LlamaScope LXA SAE Feature Steering + Logit Difference 평가
(layer 15 attention output steering)

Steering 공식: attn_output[layer] += sign * c * combined_vector
  sign = +1 (direction='high'), -1 (direction='low')

Hook 위치: model.model.layers[layer].self_attn
"""

import torch
from dataclasses import dataclass
from typing import Dict

from config import LOGIT_PROMPT_TEMPLATE, DEFAULT_STEERING_COEFF, SAE_LAYER


@dataclass
class SAESteeringConfig:
    """SAE 스티어링 설정 (단일 layer)"""
    trait: str
    feature_indices: list
    combined_vector: torch.Tensor
    coeff: float = DEFAULT_STEERING_COEFF
    layer: int = SAE_LAYER


class SAESteerer:
    """
    Llama 모델의 attention output에 SAE feature steering 적용 + logit 차이 계산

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

    def apply_steering(self, config: SAESteeringConfig, direction: str = 'high'):
        """
        attention output에 SAE feature steering hook 등록

        Args:
            config: SAESteeringConfig
            direction: 'high' → +coeff, 'low' → -coeff
        """
        self.reset()

        sign = 1.0 if direction == 'high' else -1.0
        displacement = (sign * config.coeff * config.combined_vector).to(
            device=self.device,
            dtype=next(self.model.parameters()).dtype
        )

        attn_module = self.model.model.layers[config.layer].self_attn

        def hook_fn(module, input, output):
            attn_out = output[0]
            d = displacement.to(attn_out.device)
            new_attn_out = attn_out + d
            return (new_attn_out,) + output[1:]

        handle = attn_module.register_forward_hook(hook_fn)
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
