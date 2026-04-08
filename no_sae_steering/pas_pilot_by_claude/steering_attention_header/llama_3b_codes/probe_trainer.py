"""
probe_trainer.py
================
Probe 학습 및 Direction 탐색

논문 4.2절:
- agree/disagree 쌍에서 차이 벡터(difference vector) 계산
- 각 head에 대해 LogisticRegression probe 학습
- 60% train / 40% validation split
- Validation accuracy 기준 Top-K head 선택
- 선택된 head의 정규화된 probe weights가 direction
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
from tqdm import tqdm

from config import (
    DEFAULT_TRAIN_RATIO, DEFAULT_NUM_HEADS,
    PROBE_MAX_ITER, PROBE_RANDOM_STATE, NORM_EPS
)


@dataclass
class ProbeResult:
    """단일 head의 probe 학습 결과"""
    layer: int
    head: int
    train_acc: float
    val_acc: float
    direction: np.ndarray  # 정규화된 probe weights (shape: head_dim)
    probe: LogisticRegression


@dataclass
class InterventionHead:
    """Intervention 대상 head 정보"""
    layer: int
    head: int
    direction: np.ndarray  # 정규화된 direction vector
    sigma: float           # direction 방향 activation의 std (개별 activation 스케일)
    val_acc: float         # validation accuracy


class ProbeTrainer:
    """
    Head별 probe 학습 및 direction 탐색

    논문 방식 (Difference Vector):
    1. 동일 문항의 agree/disagree activation 쌍에서 차이 벡터 계산:
       d_i = x_agree_i - x_disagree_i
       - content 정보(두 응답에 공통)가 상쇄되고 성격 방향성만 남음
    2. 각 head에 대해 probe (LogisticRegression) 학습
       - features: d_i (차이 벡터)
       - labels: item key 방향 (label=1 → d가 high-trait 방향, label=0 → d가 low-trait 방향)
    3. Validation accuracy로 head 랭킹
    4. Top-K head의 정규화된 weights를 direction으로 사용
    5. Sigma는 개별 activation 스케일로 계산 (steering 강도 교정용)
    """

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        random_state: int = PROBE_RANDOM_STATE
    ):
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.train_ratio = train_ratio
        self.random_state = random_state

        # 결과 저장
        self.probe_results: List[ProbeResult] = []
        self.top_heads: List[InterventionHead] = []

    def prepare_training_data(
        self,
        agree_activations: np.ndarray,
        disagree_activations: np.ndarray,
        labels: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Probe 학습용 데이터 준비 (Difference Vector 방식)

        동일 문항 내 agree/disagree의 대조를 직접 활용:
          d_i = x_agree_i - x_disagree_i

        - label=1 (positive-keyed): d_i가 high-trait 방향을 가리킴
        - label=0 (negative-keyed): d_i가 low-trait 방향을 가리킴
          (high-trait 응답이 disagree이므로 agree-disagree = low-high)

        이 방식의 핵심:
        - 두 응답에 공통된 문항 content 정보(x_agree ∩ x_disagree)가 상쇄됨
        - 성격 방향성(personality direction)만 순수하게 추출됨
        - N 샘플만 사용 (기존 2N 대비 정보 순도 향상)

        Args:
            agree_activations: (n_samples, num_layers, num_heads, head_dim)
            disagree_activations: (n_samples, num_layers, num_heads, head_dim)
            labels: (n_samples,) - item key 방향 (1=positive-keyed, 0=negative-keyed)

        Returns:
            X: (n_samples, num_layers, num_heads, head_dim) - 차이 벡터
            y: (n_samples,) - item key 방향 레이블 (그대로 유지)
        """
        # 차이 벡터 계산: x_agree - x_disagree
        # label=1 items → d points in high-trait direction
        # label=0 items → d points in low-trait direction (negated high-trait)
        diff_activations = agree_activations - disagree_activations

        return diff_activations, labels

    def train_probes(
        self,
        X: np.ndarray,
        y: np.ndarray,
        show_progress: bool = True
    ) -> List[ProbeResult]:
        """
        모든 head에 대해 probe 학습

        Args:
            X: (n_samples, num_layers, num_heads, head_dim) - 차이 벡터
            y: (n_samples,) - item key 방향 레이블
            show_progress: tqdm 표시 여부

        Returns:
            ProbeResult 리스트 (num_layers * num_heads 개)
        """
        n_samples = X.shape[0]

        # Train/validation split
        np.random.seed(self.random_state)
        indices = np.arange(n_samples)
        np.random.shuffle(indices)

        train_size = int(n_samples * self.train_ratio)
        train_idx = indices[:train_size]
        val_idx = indices[train_size:]

        print(f"Training probes on difference vectors: {len(train_idx)} train, {len(val_idx)} validation samples")

        # Label 분포 확인
        y_train = y[train_idx]
        y_val = y[val_idx]
        print(f"  Train labels: {(y_train==1).sum()} pos-keyed, {(y_train==0).sum()} neg-keyed")
        print(f"  Val labels: {(y_val==1).sum()} pos-keyed, {(y_val==0).sum()} neg-keyed")

        self.probe_results = []

        total_heads = self.num_layers * self.num_heads
        iterator = range(total_heads)
        if show_progress:
            iterator = tqdm(iterator, desc="Training probes")

        for flat_idx in iterator:
            layer = flat_idx // self.num_heads
            head = flat_idx % self.num_heads

            # 해당 head의 차이 벡터 추출
            X_head = X[:, layer, head, :]  # (n_samples, head_dim)

            X_train = X_head[train_idx]
            X_val = X_head[val_idx]

            # NaN/inf 처리
            if not np.isfinite(X_train).all():
                X_train = np.nan_to_num(X_train, nan=0.0, posinf=0.0, neginf=0.0)
            if not np.isfinite(X_val).all():
                X_val = np.nan_to_num(X_val, nan=0.0, posinf=0.0, neginf=0.0)

            # Probe 학습 (class_weight='balanced': key 불균형 보정)
            try:
                probe = LogisticRegression(
                    random_state=self.random_state,
                    max_iter=PROBE_MAX_ITER,
                    solver='lbfgs',
                    class_weight='balanced'
                )
                probe.fit(X_train, y_train)

                # 정확도 계산
                train_acc = accuracy_score(y_train, probe.predict(X_train))
                val_acc = accuracy_score(y_val, probe.predict(X_val))

                # Direction 추출 및 정규화
                direction = probe.coef_[0]  # shape: (head_dim,)
                norm = np.linalg.norm(direction)
                if norm > NORM_EPS:
                    direction = direction / norm
                else:
                    direction = np.zeros_like(direction)

            except Exception as e:
                print(f"  Warning: Probe training failed for layer {layer}, head {head}: {e}")
                probe = None
                train_acc = 0.5
                val_acc = 0.5
                direction = np.zeros(self.head_dim)

            result = ProbeResult(
                layer=layer,
                head=head,
                train_acc=train_acc,
                val_acc=val_acc,
                direction=direction,
                probe=probe
            )
            self.probe_results.append(result)

        return self.probe_results

    def select_top_heads(
        self,
        X_sigma: np.ndarray,
        num_heads: int = DEFAULT_NUM_HEADS
    ) -> List[InterventionHead]:
        """
        Validation accuracy 기준 Top-K head 선택

        Args:
            X_sigma: 개별 activation 데이터 (sigma 계산용)
                     shape: (n_samples, num_layers, num_heads, head_dim)
                     차이 벡터가 아닌 실제 activation (agree)을 사용하여
                     steering 시 alpha 스케일이 개별 activation 공간에서 교정됨
            num_heads: 선택할 head 수 (K)

        Returns:
            InterventionHead 리스트
        """
        if not self.probe_results:
            raise ValueError("No probe results. Call train_probes() first.")

        # Validation accuracy로 정렬
        sorted_results = sorted(
            self.probe_results,
            key=lambda r: r.val_acc,
            reverse=True
        )

        # Top-K 선택
        top_k = sorted_results[:num_heads]

        print(f"\nTop {num_heads} heads by validation accuracy:")
        print(f"  Accuracy range: {top_k[-1].val_acc:.4f} ~ {top_k[0].val_acc:.4f}")

        self.top_heads = []

        for result in top_k:
            # Sigma 계산: 개별 activation을 direction에 projection한 값들의 std
            # (차이 벡터가 아닌 실제 activation 스케일 사용 → steering alpha 교정)
            X_head = X_sigma[:, result.layer, result.head, :]  # (n_samples, head_dim)

            # Direction 방향 projection
            projections = X_head @ result.direction  # (n_samples,)
            sigma = np.std(projections)

            if not np.isfinite(sigma) or sigma < NORM_EPS:
                sigma = 1.0  # 기본값

            intervention_head = InterventionHead(
                layer=result.layer,
                head=result.head,
                direction=result.direction,
                sigma=sigma,
                val_acc=result.val_acc
            )
            self.top_heads.append(intervention_head)

        return self.top_heads

    def get_intervention_dict(self) -> Dict[str, List[Tuple[int, np.ndarray, float]]]:
        """
        Steering에 사용할 intervention 딕셔너리 반환

        Returns:
            {layer_name: [(head_idx, direction, sigma), ...]}
        """
        if not self.top_heads:
            raise ValueError("No top heads selected. Call select_top_heads() first.")

        interventions = {}

        for head in self.top_heads:
            layer_name = f"model.layers.{head.layer}.self_attn.head_out"

            if layer_name not in interventions:
                interventions[layer_name] = []

            interventions[layer_name].append((
                head.head,
                head.direction,
                head.sigma
            ))

        # Head index로 정렬
        for layer_name in interventions:
            interventions[layer_name] = sorted(
                interventions[layer_name],
                key=lambda x: x[0]
            )

        return interventions

    def get_accuracy_stats(self) -> Dict[str, float]:
        """전체 probe accuracy 통계"""
        if not self.probe_results:
            return {}

        val_accs = [r.val_acc for r in self.probe_results]
        train_accs = [r.train_acc for r in self.probe_results]

        return {
            'mean_val_acc': np.mean(val_accs),
            'std_val_acc': np.std(val_accs),
            'max_val_acc': np.max(val_accs),
            'min_val_acc': np.min(val_accs),
            'mean_train_acc': np.mean(train_accs),
            'above_random': np.sum(np.array(val_accs) > 0.55) / len(val_accs)
        }


def train_and_select_heads(
    agree_activations: np.ndarray,
    disagree_activations: np.ndarray,
    labels: np.ndarray,
    num_layers: int,
    num_heads: int,
    head_dim: int,
    num_to_select: int = DEFAULT_NUM_HEADS,
    train_ratio: float = DEFAULT_TRAIN_RATIO
) -> Tuple[ProbeTrainer, Dict]:
    """
    전체 파이프라인: probe 학습 → top head 선택 → intervention dict 생성

    Difference Vector 방식:
    - probe 학습: d = x_agree - x_disagree (차이 벡터, N 샘플)
    - sigma 계산: agree_activations (개별 activation 스케일, steering 교정용)

    Returns:
        (trainer, intervention_dict)
    """
    trainer = ProbeTrainer(
        num_layers=num_layers,
        num_heads=num_heads,
        head_dim=head_dim,
        train_ratio=train_ratio
    )

    # 차이 벡터 기반 데이터 준비
    X_diff, y = trainer.prepare_training_data(agree_activations, disagree_activations, labels)
    print(f"Prepared difference vector data: X shape {X_diff.shape}, y shape {y.shape}")
    print(f"  (N samples instead of 2N: content information cancelled via x_agree - x_disagree)")

    # Probe 학습 (차이 벡터 사용)
    trainer.train_probes(X_diff, y)

    # 통계 출력
    stats = trainer.get_accuracy_stats()
    print(f"\nProbe accuracy statistics:")
    print(f"  Mean val acc: {stats['mean_val_acc']:.4f} ± {stats['std_val_acc']:.4f}")
    print(f"  Range: [{stats['min_val_acc']:.4f}, {stats['max_val_acc']:.4f}]")
    print(f"  Above random (>0.55): {stats['above_random']*100:.1f}%")

    # Top head 선택 (sigma는 agree 개별 activation 스케일로 계산)
    trainer.select_top_heads(agree_activations, num_to_select)

    # Intervention dict 생성
    intervention_dict = trainer.get_intervention_dict()
    print(f"\nIntervention layers: {len(intervention_dict)}")
    for layer_name, heads in intervention_dict.items():
        print(f"  {layer_name}: {len(heads)} heads")

    return trainer, intervention_dict


if __name__ == "__main__":
    print("ProbeTrainer module loaded.")
    print("Usage: train_and_select_heads(agree_acts, disagree_acts, labels, ...)")
