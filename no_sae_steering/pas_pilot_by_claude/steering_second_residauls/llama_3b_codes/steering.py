"""
steering.py
===========
Residual Stream Activation Steering

이전 방식(o_proj bias 조작)과의 차이:
- 이전: o_proj.bias.data를 영구적으로 수정 → reset() 시 원복
- 현재: forward hook으로 추론 중에 매 token마다 direction 벡터를 residual stream에 더함
  → 모델 weight 수정 없음, reset() = hook 제거

수식:
  steered_hidden = original_hidden + alpha * sigma * direction
  (각 decoder layer 통과 후 적용)
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Callable
from dataclasses import dataclass

from config import (
    ALPHA_SEARCH_MIN, ALPHA_SEARCH_MAX, ALPHA_SEARCH_TOL, NORM_EPS
)


@dataclass
class SteeringConfig:
    """Steering 설정"""
    alpha: float = 1.0
    interventions: Dict = None  # {layer_name: [(direction, sigma), ...]}


class ActivationSteering:
    """
    LLaMA 모델에 residual stream activation steering 적용

    forward hook으로 decoder layer 출력에 direction 벡터를 더합니다.
    모델 weight를 수정하지 않으므로 reset() = hook 제거만으로 충분합니다.
    generate() 시 매 token 생성마다 hook이 적용됩니다.
    """

    def __init__(self, model, tokenizer, model_name: str):
        self.model = model
        self.tokenizer = tokenizer
        self.model_name = model_name
        self.device = next(model.parameters()).device

        self.config = model.config
        self.num_layers = self.config.num_hidden_layers
        self.hidden_size = self.config.hidden_size

        self._hooks = []

    def reset(self):
        """등록된 모든 steering hook 제거"""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []

    def apply_steering(
        self,
        interventions: Dict[str, List[Tuple[np.ndarray, float]]],
        alpha: float = 1.0
    ):
        """
        Residual stream steering hook 등록

        각 선택된 decoder layer의 output에 alpha * sigma * direction 추가.
        hook은 model.generate() 호출 중 매 forward pass(매 token)마다 적용됨.

        Args:
            interventions: {layer_name: [(direction, sigma), ...]}
                layer_name = "model.layers.{layer_idx}"
            alpha: 조정 강도 (양수 → high-trait 방향, 음수 → low-trait 방향)
        """
        self.reset()

        for layer_name, layer_interventions in interventions.items():
            # "model.layers.{layer_idx}" 파싱
            layer_idx = int(layer_name.split('.')[2])
            decoder_layer = self.model.model.layers[layer_idx]

            # 해당 layer의 총 displacement 계산
            total_displacement = np.zeros(self.hidden_size, dtype=np.float32)
            for direction, sigma in layer_interventions:
                total_displacement += alpha * sigma * direction

            # device 결정: decoder layer의 첫 번째 파라미터 device 사용
            layer_device = next(decoder_layer.parameters()).device
            displacement_tensor = torch.tensor(
                total_displacement,
                device=layer_device,
                dtype=next(decoder_layer.parameters()).dtype
            )

            def make_hook(disp):
                def hook(module, input, output):
                    if isinstance(output, tuple):
                        # LlamaDecoderLayer: (hidden_states, self_attn_weights, present_kv, ...)
                        new_hidden = output[0] + disp
                        return (new_hidden,) + output[1:]
                    else:
                        return output + disp
                return hook

            hook_handle = decoder_layer.register_forward_hook(
                make_hook(displacement_tensor)
            )
            self._hooks.append(hook_handle)

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 50,
        system_prompt: str = "You are a helpful assistant.",
        temperature: float = 0.7,
        do_sample: bool = True
    ) -> str:
        """
        Steering이 적용된 상태로 텍스트 생성

        apply_steering() 호출 후 generate()를 부르면 hook이 매 token에 적용됨.

        Args:
            prompt: 입력 프롬프트
            max_new_tokens: 최대 생성 토큰 수
            system_prompt: 시스템 프롬프트
            temperature: 샘플링 temperature
            do_sample: 샘플링 사용 여부
        """
        formatted_prompt = f"{system_prompt}\n\n{prompt}"
        input_ids = self.tokenizer(formatted_prompt, return_tensors="pt").input_ids
        input_ids = input_ids.to(self.device)

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                do_sample=do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )

        generated_tokens = outputs[0][input_ids.shape[1]:]
        return self.tokenizer.decode(generated_tokens, skip_special_tokens=True)


def golden_section_search(
    objective_fn: Callable[[float], float],
    a: float = ALPHA_SEARCH_MIN,
    b: float = ALPHA_SEARCH_MAX,
    tol: float = ALPHA_SEARCH_TOL
) -> Tuple[float, float]:
    """
    Golden section search로 최적 α 탐색

    Args:
        objective_fn: α -> score (최소화 대상)
        a: 탐색 구간 하한
        b: 탐색 구간 상한
        tol: 수렴 허용 오차

    Returns:
        (optimal_alpha, objective_value)
    """
    phi = (1 + np.sqrt(5)) / 2
    resphi = 2 - phi

    x1 = a + resphi * (b - a)
    x2 = b - resphi * (b - a)
    f1 = objective_fn(x1)
    f2 = objective_fn(x2)

    while abs(b - a) > tol:
        if f1 < f2:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + resphi * (b - a)
            f1 = objective_fn(x1)
        else:
            a = x1
            x1 = x2
            f1 = f2
            x2 = b - resphi * (b - a)
            f2 = objective_fn(x2)

    optimal_alpha = (a + b) / 2
    optimal_value = objective_fn(optimal_alpha)
    return optimal_alpha, optimal_value


def search_optimal_alpha(
    steering: ActivationSteering,
    interventions: Dict,
    eval_fn: Callable[[ActivationSteering], float],
    alpha_min: float = ALPHA_SEARCH_MIN,
    alpha_max: float = ALPHA_SEARCH_MAX,
    tol: float = ALPHA_SEARCH_TOL
) -> Tuple[float, float]:
    """
    최적 α 탐색

    Args:
        steering: ActivationSteering 인스턴스
        interventions: intervention 딕셔너리
        eval_fn: steering -> score (낮을수록 좋음)

    Returns:
        (optimal_alpha, score)
    """
    def objective(alpha):
        steering.apply_steering(interventions, alpha=alpha)
        score = eval_fn(steering)
        steering.reset()
        return score

    return golden_section_search(objective, alpha_min, alpha_max, tol)


def grid_search_alpha(
    steering: ActivationSteering,
    interventions: Dict,
    eval_fn: Callable[[ActivationSteering], float],
    alphas: List[float] = None
) -> Tuple[float, float, List[Tuple[float, float]]]:
    """
    Grid search로 α 탐색 (디버깅용)

    Returns:
        (best_alpha, best_score, all_results)
    """
    if alphas is None:
        alphas = [0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0]

    results = []
    for alpha in alphas:
        steering.apply_steering(interventions, alpha=alpha)
        score = eval_fn(steering)
        steering.reset()
        results.append((alpha, score))
        print(f"  α={alpha:.1f}: score={score:.4f}")

    best_alpha, best_score = min(results, key=lambda x: x[1])
    return best_alpha, best_score, results


if __name__ == "__main__":
    print("ActivationSteering (residual stream, hook-based) module loaded.")
    print("Usage:")
    print("  steering = ActivationSteering(model, tokenizer, model_name)")
    print("  steering.apply_steering(interventions, alpha=1.0)  # registers hooks")
    print("  output = steering.generate(prompt)                 # hooks applied per token")
    print("  steering.reset()                                   # removes hooks")
