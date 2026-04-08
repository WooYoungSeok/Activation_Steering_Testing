"""
sae_steerer.py
==============
LlamaScope SAE Feature Steering + Logit Difference 평가
(find_high_feature/sae_steerer.py의 Llama 버전)

Steering 공식: R_l += sign * c * combined_vector
  sign = +1 (direction='high'), -1 (direction='low')
  combined_vector = score-weighted sum of W_dec[selected_features]

Hook 위치: model.model.layers[SAE_LAYER] (Llama와 Gemma 동일한 접근 패턴)
"""

import torch
from dataclasses import dataclass
from typing import List, Dict

from config import SAE_LAYER, LOGIT_PROMPT_TEMPLATE, DEFAULT_STEERING_COEFF


@dataclass
class SAESteeringConfig:
    """SAE 스티어링 설정"""
    trait: str
    feature_indices: List[int]
    combined_vector: torch.Tensor   # (d_model=4096,)
    coeff: float = DEFAULT_STEERING_COEFF
    layer: int = SAE_LAYER


class SAESteerer:
    """
    Llama 모델에 SAE feature steering 적용 + logit 차이 계산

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
        SAE feature steering hook 등록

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

        # Llama: model.model.layers[layer] (Gemma와 동일한 접근 패턴)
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
        """
        설문 문항에 대한 logit(Yes) - logit(No) 계산

        Llama는 system role을 지원하지만, 단순 로짓 평가이므로
        LOGIT_PROMPT_TEMPLATE을 직접 tokenize하여 사용.
        """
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
