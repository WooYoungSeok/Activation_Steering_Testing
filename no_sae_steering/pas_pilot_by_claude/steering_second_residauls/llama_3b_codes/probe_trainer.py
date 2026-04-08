"""
probe_trainer.py
================
Probe 학습 및 Direction 탐색 (Residual Stream 버전)

activation_extractor.py가 (num_layers, hidden_size) 형태를 반환하므로,
head별이 아닌 layer별로 probe를 학습합니다.

변경사항 (head-wise → layer-wise):
- 입력 shape: (n_samples, num_layers, hidden_size)
- 단위: (layer, head) pair → layer
- ProbeResult.head 필드 제거
- InterventionHead → InterventionLayer
- get_intervention_dict(): {layer_name: [(direction, sigma)]}
  where layer_name = "model.layers.{layer_idx}"
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from typing import List, Dict, Tuple
from dataclasses import dataclass
from tqdm import tqdm

from config import (
    DEFAULT_TRAIN_RATIO, DEFAULT_NUM_LAYERS,
    PROBE_MAX_ITER, PROBE_RANDOM_STATE, NORM_EPS
)


@dataclass
class ProbeResult:
    """단일 layer의 probe 학습 결과"""
    layer: int
    train_acc: float
    val_acc: float
    direction: np.ndarray  # 정규화된 probe weights (shape: hidden_size)
    probe: LogisticRegression


@dataclass
class InterventionLayer:
    """Intervention 대상 layer 정보"""
    layer: int
    direction: np.ndarray  # 정규화된 direction vector (hidden_size,)
    sigma: float           # direction 방향 residual activation의 std
    val_acc: float


class ProbeTrainer:
    """
    Layer별 probe 학습 및 direction 탐색 (Residual Stream 버전)

    Difference Vector 방식:
    1. d_i = x_agree_i - x_disagree_i  (layer별 residual stream 차이)
    2. 각 layer에 대해 LogisticRegression probe 학습
    3. Validation accuracy 기준 Top-K layer 선택
    4. 선택된 layer의 정규화된 probe weights가 steering direction
    5. Sigma: agree activation을 direction에 projection한 값의 std
    """

    def __init__(
        self,
        num_layers: int,
        hidden_size: int,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        random_state: int = PROBE_RANDOM_STATE
    ):
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.train_ratio = train_ratio
        self.random_state = random_state

        self.probe_results: List[ProbeResult] = []
        self.top_layers: List[InterventionLayer] = []

    def prepare_training_data(
        self,
        agree_activations: np.ndarray,
        disagree_activations: np.ndarray,
        labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Probe 학습용 차이 벡터 계산

        Args:
            agree_activations: (n_samples, num_layers, hidden_size)
            disagree_activations: (n_samples, num_layers, hidden_size)
            labels: (n_samples,)

        Returns:
            X: (n_samples, num_layers, hidden_size) - 차이 벡터
            y: (n_samples,)
        """
        return agree_activations - disagree_activations, labels

    def train_probes(
        self,
        X: np.ndarray,
        y: np.ndarray,
        show_progress: bool = True
    ) -> List[ProbeResult]:
        """
        모든 layer에 대해 probe 학습

        Args:
            X: (n_samples, num_layers, hidden_size) - 차이 벡터
            y: (n_samples,) - item key 방향 레이블
        """
        n_samples = X.shape[0]

        np.random.seed(self.random_state)
        indices = np.arange(n_samples)
        np.random.shuffle(indices)

        train_size = int(n_samples * self.train_ratio)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]

        y_train = y[train_idx]
        y_val = y[val_idx]

        print(f"Training probes on residual stream difference vectors: "
              f"{len(train_idx)} train, {len(val_idx)} validation samples")
        print(f"  Input dim per layer: {self.hidden_size}")
        print(f"  Train labels: {(y_train==1).sum()} pos-keyed, {(y_train==0).sum()} neg-keyed")
        print(f"  Val labels: {(y_val==1).sum()} pos-keyed, {(y_val==0).sum()} neg-keyed")

        self.probe_results = []

        iterator = range(self.num_layers)
        if show_progress:
            iterator = tqdm(iterator, desc="Training layer probes")

        for layer in iterator:
            X_layer = X[:, layer, :]  # (n_samples, hidden_size)

            X_train = X_layer[train_idx]
            X_val = X_layer[val_idx]

            if not np.isfinite(X_train).all():
                X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(X_val).all():
                X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)

            try:
                probe = LogisticRegression(
                    random_state=self.random_state,
                    max_iter=PROBE_MAX_ITER,
                    solver='lbfgs',
                    class_weight='balanced'
                )
                probe.fit(X_train, y_train)

                train_acc = accuracy_score(y_train, probe.predict(X_train))
                val_acc = accuracy_score(y_val, probe.predict(X_val))

                # Direction: 정규화된 probe 가중치
                direction = probe.coef_[0]  # (hidden_size,)
                norm = np.linalg.norm(direction)
                if norm > NORM_EPS:
                    direction = direction / norm
                else:
                    direction = np.zeros_like(direction)

            except Exception as e:
                print(f"  Warning: Probe training failed for layer {layer}: {e}")
                probe = None
                train_acc = 0.5
                val_acc = 0.5
                direction = np.zeros(self.hidden_size)

            self.probe_results.append(ProbeResult(
                layer=layer,
                train_acc=train_acc,
                val_acc=val_acc,
                direction=direction,
                probe=probe
            ))

        return self.probe_results

    def select_top_layers(
        self,
        X_sigma: np.ndarray,
        num_layers: int = DEFAULT_NUM_LAYERS
    ) -> List[InterventionLayer]:
        """
        Validation accuracy 기준 Top-K layer 선택

        Args:
            X_sigma: agree activations (n_samples, num_layers, hidden_size) - sigma 계산용
            num_layers: 선택할 layer 수 (K)
        """
        if not self.probe_results:
            raise ValueError("No probe results. Call train_probes() first.")

        # val_acc 기준 정렬, 최대 num_layers 선택
        sorted_results = sorted(
            self.probe_results, key=lambda r: r.val_acc, reverse=True
        )
        top_k = sorted_results[:num_layers]

        print(f"\nTop {len(top_k)} layers by validation accuracy:")
        print(f"  Accuracy range: {top_k[-1].val_acc:.4f} ~ {top_k[0].val_acc:.4f}")

        self.top_layers = []

        for result in top_k:
            # Sigma: agree residual activation을 direction에 projection한 값들의 std
            X_layer = X_sigma[:, result.layer, :]  # (n_samples, hidden_size)
            projections = X_layer @ result.direction  # (n_samples,)
            sigma = float(np.std(projections))

            if not np.isfinite(sigma) or sigma < NORM_EPS:
                sigma = 1.0

            self.top_layers.append(InterventionLayer(
                layer=result.layer,
                direction=result.direction,
                sigma=sigma,
                val_acc=result.val_acc
            ))

        return self.top_layers

    def get_intervention_dict(self) -> Dict[str, List[Tuple[np.ndarray, float]]]:
        """
        Steering에 사용할 intervention 딕셔너리 반환

        Returns:
            {layer_name: [(direction, sigma)]}
            layer_name = "model.layers.{layer_idx}"
        """
        if not self.top_layers:
            raise ValueError("No top layers selected. Call select_top_layers() first.")

        interventions = {}
        for layer in self.top_layers:
            layer_name = f"model.layers.{layer.layer}"
            interventions[layer_name] = [(layer.direction, layer.sigma)]

        return interventions

    def get_accuracy_stats(self) -> Dict[str, float]:
        """전체 probe accuracy 통계"""
        if not self.probe_results:
            return {}

        val_accs = [r.val_acc for r in self.probe_results]
        train_accs = [r.train_acc for r in self.probe_results]

        return {
            'mean_val_acc': float(np.mean(val_accs)),
            'std_val_acc': float(np.std(val_accs)),
            'max_val_acc': float(np.max(val_accs)),
            'min_val_acc': float(np.min(val_accs)),
            'mean_train_acc': float(np.mean(train_accs)),
            'above_random': float(np.sum(np.array(val_accs) > 0.55) / len(val_accs))
        }


def train_and_select_layers(
    agree_activations: np.ndarray,
    disagree_activations: np.ndarray,
    labels: np.ndarray,
    num_layers: int,
    hidden_size: int,
    num_to_select: int = DEFAULT_NUM_LAYERS,
    train_ratio: float = DEFAULT_TRAIN_RATIO
) -> Tuple['ProbeTrainer', Dict]:
    """
    전체 파이프라인: probe 학습 → top layer 선택 → intervention dict 생성

    Args:
        agree_activations: (n_samples, num_layers, hidden_size)
        disagree_activations: (n_samples, num_layers, hidden_size)
        labels: (n_samples,)
        num_layers: 모델의 전체 레이어 수
        hidden_size: 모델의 hidden dimension
        num_to_select: 선택할 top-K layer 수

    Returns:
        (trainer, intervention_dict)
    """
    trainer = ProbeTrainer(
        num_layers=num_layers,
        hidden_size=hidden_size,
        train_ratio=train_ratio
    )

    X_diff, y = trainer.prepare_training_data(agree_activations, disagree_activations, labels)
    print(f"Prepared difference vector data: X shape {X_diff.shape}, y shape {y.shape}")

    trainer.train_probes(X_diff, y)

    stats = trainer.get_accuracy_stats()
    print(f"\nProbe accuracy statistics:")
    print(f"  Mean val acc: {stats['mean_val_acc']:.4f} ± {stats['std_val_acc']:.4f}")
    print(f"  Range: [{stats['min_val_acc']:.4f}, {stats['max_val_acc']:.4f}]")
    print(f"  Above random (>0.55): {stats['above_random']*100:.1f}%")

    # sigma는 agree 개별 activation으로 계산 (residual stream 스케일 반영)
    trainer.select_top_layers(agree_activations, num_to_select)

    intervention_dict = trainer.get_intervention_dict()
    print(f"\nIntervention layers selected: {len(intervention_dict)}")
    for layer_name, items in intervention_dict.items():
        direction, sigma = items[0]
        print(f"  {layer_name}: sigma={sigma:.4f}")

    return trainer, intervention_dict


if __name__ == "__main__":
    print("ProbeTrainer (residual stream) module loaded.")
    print("Usage: train_and_select_layers(agree_acts, disagree_acts, labels, "
          "num_layers, hidden_size, num_to_select)")
