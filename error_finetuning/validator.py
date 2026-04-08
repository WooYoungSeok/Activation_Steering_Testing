"""
validator.py
============
생성된 풀이 품질 검증

기준: 최종 답이 정답과 다른지 확인
     → 같으면 필터링 (오류가 답에 영향을 줘야 함)
"""

from typing import Dict, Optional
from generator import extract_final_number


def answers_match(generated_answer: Optional[float], correct_answer: float,
                  tolerance: float = 0.01) -> bool:
    """두 답이 일치하는지 확인 (부동소수점 허용 오차 포함)"""
    if generated_answer is None:
        return False
    return abs(generated_answer - correct_answer) <= tolerance


def validate(item: Dict) -> bool:
    """
    True  → 유효한 오류 풀이 (답이 다름, 사용 가능)
    False → 필터링 대상 (답이 같거나 풀이 추출 실패)
    """
    solution      = item.get('error_solution', '')
    ground_truth  = item.get('ground_truth')

    if not solution or ground_truth is None:
        return False

    try:
        correct = float(str(ground_truth).replace(',', ''))
    except (ValueError, TypeError):
        # 숫자로 변환 불가 (예: 분수, 단어) → 통과 (수동 검토 대상)
        item['generated_answer'] = None
        item['answer_differs']   = True
        return True

    generated = extract_final_number(solution)
    if generated is None:
        item['generated_answer'] = None
        item['answer_differs']   = True
        return True

    differs = not answers_match(generated, correct)
    item['generated_answer'] = generated
    item['answer_differs']   = differs
    return differs
