"""
evaluate.py
===========
Steered 모델 평가 - Logit Difference 방식 (논문 4.2절)

평가 방식:
  Delta_steered = logit("Yes") - logit("No") for each questionnaire item
  양수 → 모델이 동의(Yes) 경향
  음수 → 모델이 비동의(No) 경향

정답 판정:
  should_agree = (trait_level == 'high') == (item.key == +1)
  correct      = (logit_diff > 0) == should_agree
  예) high trait + positive-keyed item → 동의해야 함 → logit_diff > 0이 정답
      high trait + negative-keyed item → 비동의해야 함 → logit_diff < 0이 정답
"""

from typing import Dict, List, Optional
from tqdm import tqdm

from config import (
    TRAITS, TRAIT_NAMES, STEERING_COEFFICIENTS, DEFAULT_STEERING_COEFF
)
from data_loader import Statement, Sample, get_test_items_for_trait
from sae_steerer import SAESteerer, SAESteeringConfig


def _judge(logit_diff: float, item: Statement, trait_level: str) -> Dict:
    """logit_diff가 이미 계산된 상태에서 정답 판정만 수행."""
    should_agree  = (trait_level == 'high') == (item.key == 1)
    predicted_yes = logit_diff > 0
    return {
        'item_id':    item.item_id,
        'text':       item.text[:80],
        'key':        item.key,
        'trait_level': trait_level,
        'logit_diff': logit_diff,
        'predicted':  'Yes' if predicted_yes else 'No',
        'expected':   'Yes' if should_agree else 'No',
        'correct':    predicted_yes == should_agree,
    }


def evaluate_item(
    steerer: SAESteerer,
    item: Statement,
    trait_level: str  # 'high' or 'low'
) -> Dict:
    """
    단일 설문 문항 평가 (logit_diff 계산 포함)

    Returns:
        {item_id, text, key, logit_diff, predicted, expected, correct}
    """
    logit_diff = steerer.get_logit_diff(item.text)
    return _judge(logit_diff, item, trait_level)


def evaluate_trait_baseline(
    steerer: SAESteerer,
    items: Dict[int, Statement],
    samples: List[Sample],
    test_indices: List[int],
    trait: str
) -> Dict:
    """
    Baseline (steering 없이) 평가 — evaluate_trait_steered와 동일한 기준 사용

    8개 패턴 × test items 에 대해 각 패턴의 trait_level로 정답 판정.
    should_agree = (trait_level == 'high') == (item.key == 1)
    correct      = (logit_diff > 0) == should_agree

    Returns:
        {trait, n_items, mean_logit_diff, accuracy, per_item}
    """
    steerer.reset()
    test_items = get_test_items_for_trait(items, trait, test_indices)

    if not test_items:
        print(f"  Warning: No test items found for trait '{trait}'")
        return {'trait': trait, 'n_items': 0, 'mean_logit_diff': 0.0,
                'accuracy': 0.0, 'per_item': []}

    per_item = []
    for item in test_items:
        # logit_diff는 아이템당 1회만 계산 (steering 없으므로 sample과 무관)
        logit_diff = steerer.get_logit_diff(item.text)
        for sample in samples:
            trait_level = sample.get_trait_level(trait)
            result = _judge(logit_diff, item, trait_level)
            result['case'] = sample.case
            per_item.append(result)

    logit_diffs = [x['logit_diff'] for x in per_item]
    mean_diff   = sum(logit_diffs) / len(logit_diffs)
    accuracy    = sum(r['correct'] for r in per_item) / len(per_item)

    return {
        'trait':           trait,
        'n_items':         len(test_items),
        'mean_logit_diff': mean_diff,
        'accuracy':        accuracy,
        'per_item':        per_item,
    }


def evaluate_trait_steered(
    steerer: SAESteerer,
    config: SAESteeringConfig,
    items: Dict[int, Statement],
    samples: List[Sample],
    test_indices: List[int],
    trait: str,
    coeff: float = DEFAULT_STEERING_COEFF,
    show_progress: bool = True
) -> Dict:
    """
    Steered 모델 평가 (8개 패턴 × test items)

    각 패턴의 trait_level에 따라 high/low 방향으로 steering 적용.

    Returns:
        {trait, coeff, per_sample: [...], overall_accuracy, overall_improvement}
    """
    # 해당 trait의 test items
    test_items = get_test_items_for_trait(items, trait, test_indices)
    if not test_items:
        return {'trait': trait, 'coeff': coeff, 'per_sample': [],
                'overall_accuracy': 0.0, 'overall_improvement': 0.0}

    # baseline 평가 (steering 없이)
    steerer.reset()
    baseline_results = []
    for item in test_items:
        for sample in samples:
            trait_level = sample.get_trait_level(trait)
            result = evaluate_item(steerer, item, trait_level)
            result['case'] = sample.case
            baseline_results.append(result)

    baseline_acc = sum(r['correct'] for r in baseline_results) / len(baseline_results)

    # Steered 평가: coeff만 바꾼 새 config 생성
    steered_config = SAESteeringConfig(
        trait=config.trait,
        feature_indices=config.feature_indices,
        combined_vector=config.combined_vector,
        low_feature_indices=config.low_feature_indices,
        low_combined_vector=config.low_combined_vector,
        coeff=coeff,
        layer=config.layer
    )

    per_sample = []
    iterator = tqdm(samples, desc=f"  Evaluating {TRAIT_NAMES[trait]} (coeff={coeff})") \
               if show_progress else samples

    for sample in iterator:
        trait_level = sample.get_trait_level(trait)
        direction = trait_level  # 'high' or 'low'

        steerer.apply_steering(steered_config, direction=direction)

        sample_results = []
        for item in test_items:
            result = evaluate_item(steerer, item, trait_level)
            result['case'] = sample.case
            sample_results.append(result)

        steerer.reset()

        sample_acc = sum(r['correct'] for r in sample_results) / len(sample_results)
        sample_base_acc = sum(
            r['correct'] for r in baseline_results if r['case'] == sample.case
        ) / len(test_items)

        per_sample.append({
            'case':              sample.case,
            'trait_level':       trait_level,
            'n_items':           len(test_items),
            'steered_accuracy':  sample_acc,
            'baseline_accuracy': sample_base_acc,
            'improvement':       sample_acc - sample_base_acc,
            'per_item':          sample_results,
        })

    overall_acc = sum(
        r['correct']
        for ps in per_sample
        for r in ps['per_item']
    ) / (len(samples) * len(test_items))

    return {
        'trait':               trait,
        'coeff':               coeff,
        'n_items':             len(test_items),
        'per_sample':          per_sample,
        'overall_accuracy':    overall_acc,
        'baseline_accuracy':   baseline_acc,
        'overall_improvement': overall_acc - baseline_acc,
    }


def evaluate_coefficient_sweep(
    steerer: SAESteerer,
    config: SAESteeringConfig,
    items: Dict[int, Statement],
    samples: List[Sample],
    test_indices: List[int],
    trait: str,
    coefficients: List[float] = None,
    show_progress: bool = True
) -> Dict:
    """
    Coefficient sweep으로 최적 coeff 탐색

    Returns:
        {trait, results_by_coeff, best_coeff, best_accuracy}
    """
    if coefficients is None:
        coefficients = STEERING_COEFFICIENTS

    print(f"\n[{TRAIT_NAMES[trait]}] Coefficient sweep: {coefficients}")

    results_by_coeff = {}
    for coeff in coefficients:
        result = evaluate_trait_steered(
            steerer=steerer,
            config=config,
            items=items,
            samples=samples,
            test_indices=test_indices,
            trait=trait,
            coeff=coeff,
            show_progress=show_progress
        )
        results_by_coeff[coeff] = result
        acc = result['overall_accuracy']
        impr = result['overall_improvement']
        print(f"  coeff={coeff:6.0f}: accuracy={acc:.4f} (Δ={impr:+.4f})")

    best_coeff = max(results_by_coeff, key=lambda c: results_by_coeff[c]['overall_accuracy'])
    best_accuracy = results_by_coeff[best_coeff]['overall_accuracy']

    print(f"  → Best coeff: {best_coeff}, accuracy: {best_accuracy:.4f}")

    return {
        'trait':            trait,
        'results_by_coeff': results_by_coeff,
        'best_coeff':       best_coeff,
        'best_accuracy':    best_accuracy,
    }


def print_evaluation_results(results: Dict, verbose: bool = False):
    """평가 결과 출력"""
    trait = results.get('trait', '?')
    trait_name = TRAIT_NAMES.get(trait, trait)

    print(f"\n{'='*60}")
    print(f"[{trait_name}] Evaluation Results")
    print(f"{'='*60}")
    print(f"  Coeff:            {results.get('coeff', 'N/A')}")
    print(f"  N items:          {results.get('n_items', 0)}")
    print(f"  Baseline accuracy:{results.get('baseline_accuracy', 0):.4f}")
    print(f"  Steered accuracy: {results.get('overall_accuracy', 0):.4f}")
    print(f"  Improvement:      {results.get('overall_improvement', 0):+.4f}")

    if verbose:
        for ps in results.get('per_sample', []):
            print(f"\n  {ps['case']} ({ps['trait_level']}): "
                  f"acc={ps['steered_accuracy']:.3f} "
                  f"(Δ={ps['improvement']:+.3f})")
