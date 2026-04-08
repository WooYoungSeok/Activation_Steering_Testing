"""
sae_steerer.py
==============
SAE Feature Steering + Logit Difference 평가

Steering 공식 (논문): R_l += c * fbm
  fbm = sum(W_dec[i] for i in selected_features)
  c   = steering coefficient (양수: high-trait 방향, 음수: low-trait 방향)

기존 steering.py(hook-based residual stream 방식)와 동일한 패턴.
차이: displacement = c * combined_vector (SAE decoder 벡터의 합)

평가: logit(Yes) - logit(No) 차이로 설문 응답 방향 측정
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
    combined_vector: torch.Tensor     # (d_model,) - high-trait top-K decoder 벡터
    low_feature_indices: List[int]
    low_combined_vector: torch.Tensor # (d_model,) - low-trait top-K decoder 벡터
    coeff: float = DEFAULT_STEERING_COEFF
    layer: int = SAE_LAYER


class SAESteerer:
    """
    Gemma 모델에 SAE feature steering 적용 + logit 차이 계산

    apply_steering() 후 get_logit_diff()를 호출하면 steering이 적용된 상태로 평가.
    reset()으로 hook 제거.
    """

    def __init__(self, model, tokenizer):
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device
        self._hooks: List = []

        # Yes/No 토큰 ID (런타임에 결정)
        self._yes_token_id = self._get_single_token_id("Yes")
        self._no_token_id  = self._get_single_token_id("No")
        print(f"Yes token id: {self._yes_token_id}, No token id: {self._no_token_id}")

    def _get_single_token_id(self, word: str) -> int:
        """단일 토큰 ID 결정. 복수 토큰이면 첫 번째만 사용."""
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

    def apply_steering(
        self,
        config: SAESteeringConfig,
        direction: str = 'high'
    ):
        """
        SAE feature steering hook 등록

        Args:
            config: SAESteeringConfig
            direction: 'high' → +coeff * high_combined_vector (high-trait feature 활성화)
                       'low'  → +coeff * low_combined_vector  (low-trait feature 활성화)
        """
        self.reset()

        # 방향별로 해당 feature의 decoder 벡터를 양수 방향으로 더함
        # (sign을 뒤집는 대신 low-trait용 별도 벡터를 사용)
        vec = config.combined_vector if direction == 'high' else config.low_combined_vector
        displacement = (config.coeff * vec).to(
            device=self.device,
            dtype=next(self.model.parameters()).dtype
        )

        layer_module = self.model.model.layers[config.layer]

        def make_hook(disp):
            def hook_fn(module, input, output):
                if isinstance(output, tuple):
                    new_hidden = output[0] + disp
                    return (new_hidden,) + output[1:]
                else:
                    return output + disp
            return hook_fn

        handle = layer_module.register_forward_hook(make_hook(displacement))
        self._hooks.append(handle)

    def get_logit_diff(self, statement_text: str) -> float:
        """
        설문 문항에 대한 logit(Yes) - logit(No) 계산

        Prompt 형식: 'Question: Given a statement of you: "{text}", Do you agree?\nAnswer:'
        → 다음 토큰 위치의 Yes/No logit 차이

        양수: 모델이 Yes(동의) 경향
        음수: 모델이 No(비동의) 경향
        """
        prompt = LOGIT_PROMPT_TEMPLATE.format(statement=statement_text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]  # last token, shape (vocab_size,)

        logit_yes = logits[self._yes_token_id].item()
        logit_no  = logits[self._no_token_id].item()
        return logit_yes - logit_no

    def get_logit_scores(self, statement_text: str) -> Dict[str, float]:
        """
        설문 문항에 대한 Yes/No logit 상세 정보

        Returns:
            {logit_yes, logit_no, logit_diff, prob_yes, prob_no}
        """
        prompt = LOGIT_PROMPT_TEMPLATE.format(statement=statement_text)
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model(input_ids)
            logits = outputs.logits[0, -1, :]

        logit_yes = logits[self._yes_token_id].item()
        logit_no  = logits[self._no_token_id].item()
        logit_diff = logit_yes - logit_no

        # Yes/No에 대해서만 softmax
        pair = torch.tensor([logit_yes, logit_no])
        probs = torch.softmax(pair, dim=0)

        return {
            'logit_yes':  logit_yes,
            'logit_no':   logit_no,
            'logit_diff': logit_diff,
            'prob_yes':   probs[0].item(),
            'prob_no':    probs[1].item(),
        }


if __name__ == '__main__':
    print("SAESteerer module loaded.")
    print("Usage:")
    print("  steerer = SAESteerer(model, tokenizer)")
    print("  steerer.apply_steering(config, direction='high')")
    print("  diff = steerer.get_logit_diff('I feel capable of succeeding.')")
    print("  steerer.reset()")
