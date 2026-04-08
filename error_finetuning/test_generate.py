"""
test_generate.py
================
필터링 없이 10개 응답 확인용
"""

import json
import os
from datetime import datetime

from generator import load_model, generate_error_solution
from data_loader import load_dataset
from config import OUTPUT_DIR, SYSTEM_PROMPT


def main():
    model, tokenizer = load_model()
    items = load_dataset('gsm8k')[:10]

    records = []
    for i, item in enumerate(items):
        print(f"\n[{i+1}/10] {item['task'][:60]}...")
        sol = generate_error_solution(item['task'], model, tokenizer)
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": item['task']},
        ]
        record = {
            'index':        i + 1,
            'ground_truth': item['ground_truth'],
            'input':        messages,
            'response':     sol,
        }
        records.append(record)
        print(f"  GT: {item['ground_truth']}")
        print(f"  Response: {sol}")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_file = os.path.join(OUTPUT_DIR, f"test_responses_{timestamp}.json")
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to: {out_file}")


if __name__ == '__main__':
    main()
