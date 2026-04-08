"""
steerer.py
==========
Activation Steering - residual stream hook 기반
(sae_steerer.py와 동일한 hook 패턴, SAE 없이 직접 벡터 적용)

Steering 공식:
  R_layer15 += sign * coeff * steering_vector
  sign = +1 (direction='high'), -1 (direction='low')
  steering_vector = mean(high_acts) - mean(low_acts)   (4096-dim)
"""

import torch
from dataclasses import dataclass
from typing import List, Dict

from config import STEERING_LAYER, LOGIT_PROMPT_TEMPLATE, DEFAULT_STEERING_COEFF


@dataclass
class SteeringConfig:
    """Activation steering 설정"""
    trait: str
    steering_vector: torch.Tensor   # (d_model=4096,)
    coeff: float = DEFAULT_STEERING_COEFF
    layer: int = STEERING_LAYER


class Steerer:
    """
    Llama 모델에 activation steering 적용 + logit 차이 계산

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
        """등록된 모든 hook 제거"""
        for h in self._hooks:
            h.remove()
        self._hooks = []

    def apply_steering(self, config: SteeringConfig, direction: str = 'high'):
        """
        Activation steering hook 등록

        Args:
            config: SteeringConfig
            direction: 'high' → +coeff * steering_vector
                       'low'  → -coeff * steering_vector
        """
        self.reset()

        sign = 1.0 if direction == 'high' else -1.0
        displacement = (sign * config.coeff * config.steering_vector).to(
            device=self.device,
            dtype=next(self.model.parameters()).dtype
        )

        layer_module = self.model.model.layers[config.layer]

        def make_hook(disp):
            def hook_fn(module, input, output):
                d = disp.to(output[0].device) if isinstance(output, tuple) else disp.to(output.device)
                if isinstance(output, tuple):
                    new_hidden = output[0] + d
                    return (new_hidden,) + output[1:]
                else:
                    return output + d
            return hook_fn

        handle = layer_module.register_forward_hook(make_hook(displacement))
        self._hooks.append(handle)

    def get_logit_diff(self, statement_text: str) -> float:
        """logit(Yes) - logit(No) 계산"""
        prompt = LOGIT_PROMPT_TEMPLATE.format(statement=statement_text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]

        return logits[self._yes_token_id].item() - logits[self._no_token_id].item()

    def get_logit_scores(self, statement_text: str) -> Dict[str, float]:
        """Yes/No logit 상세 정보"""
        prompt = LOGIT_PROMPT_TEMPLATE.format(statement=statement_text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]

        logit_yes = logits[self._yes_token_id].item()
        logit_no  = logits[self._no_token_id].item()
        pair  = torch.tensor([logit_yes, logit_no])
        probs = torch.softmax(pair, dim=0)

        return {
            'logit_yes':  logit_yes,
            'logit_no':   logit_no,
            'logit_diff': logit_yes - logit_no,
            'prob_yes':   probs[0].item(),
            'prob_no':    probs[1].item(),
        }
