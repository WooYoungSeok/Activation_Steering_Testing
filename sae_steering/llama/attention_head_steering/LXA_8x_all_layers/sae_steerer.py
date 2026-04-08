"""
sae_steerer.py
==============
LlamaScope SAE Feature Steering + Logit Difference 평가
(전 layer attention output steering 버전)

Steering 공식: attn_output[layer] += sign * c * combined_vector[layer]
  sign = +1 (direction='high'), -1 (direction='low')
  combined_vector = layer별 score-weighted sum of W_dec[selected_features]

Hook 위치: model.model.layers[layer].self_attn (각 관련 layer)
"""

import torch
from dataclasses import dataclass, field
from typing import List, Dict

from config import LOGIT_PROMPT_TEMPLATE, DEFAULT_STEERING_COEFF


@dataclass
class SAESteeringConfig:
    """SAE 스티어링 설정 (multi-layer)"""
    trait: str
    features: List[Dict]                           # [{layer, index, score, ...}, ...]
    steering_vectors_by_layer: Dict[int, torch.Tensor]  # {layer: (4096,)}
    coeff: float = DEFAULT_STEERING_COEFF


class SAESteerer:
    """
    Llama 모델에 multi-layer SAE feature steering 적용 + logit 차이 계산

    apply_steering() 후 get_logit_diff()를 호출하면 steering이 적용된 상태로 평가.
    reset()으로 hook 제거.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self._hooks: List = []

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
        multi-layer SAE feature steering hook 등록

        Args:
            config: SAESteeringConfig (layer별 steering vector 포함)
            direction: 'high' → +coeff, 'low' → -coeff
        """
        self.reset()

        sign = 1.0 if direction == 'high' else -1.0

        for layer_idx, combined_vector in config.steering_vectors_by_layer.items():
            displacement = (sign * config.coeff * combined_vector).to(
                device=self.device,
                dtype=next(self.model.parameters()).dtype
            )

            attn_module = self.model.model.layers[layer_idx].self_attn

            def make_hook(disp):
                def hook_fn(module, input, output):
                    attn_out = output[0]
                    d = disp.to(attn_out.device)
                    new_attn_out = attn_out + d
                    return (new_attn_out,) + output[1:]
                return hook_fn

            handle = attn_module.register_forward_hook(make_hook(displacement))
            self._hooks.append(handle)

        n_layers = len(config.steering_vectors_by_layer)
        print(f"  Steering applied: {n_layers} layer(s), coeff={config.coeff}, direction={direction}")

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

    def get_logit_scores(self, statement_text: str) -> Dict[str, float]:
        """Yes/No logit 상세 정보"""
        prompt = LOGIT_PROMPT_TEMPLATE.format(statement=statement_text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]

        logit_yes = logits[self._yes_token_id].item()
        logit_no  = logits[self._no_token_id].item()
        logit_diff = logit_yes - logit_no

        pair = torch.tensor([logit_yes, logit_no])
        probs = torch.softmax(pair, dim=0)

        return {
            'logit_yes':  logit_yes,
            'logit_no':   logit_no,
            'logit_diff': logit_diff,
            'prob_yes':   probs[0].item(),
            'prob_no':    probs[1].item(),
        }
