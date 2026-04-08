"""
data_loader.py
==============
로컬 parquet 파일에서 데이터 로드

컬럼 매핑:
  platinum_prompt_no_cot → task (GPT-4.1-nano 입력)
  platinum_target        → ground_truth (정답 검증용)
"""

import pandas as pd
from typing import List, Dict

from config import DATASET_FILES


def _extract_target(val) -> str:
    """platinum_target: array(['18'], dtype=object) → '18'"""
    if hasattr(val, '__iter__') and not isinstance(val, str):
        return str(list(val)[0])
    return str(val)


def load_dataset(name: str) -> List[Dict]:
    filepath = DATASET_FILES[name]
    df = pd.read_parquet(filepath)

    items = []
    for _, row in df.iterrows():
        if str(row.get('cleaning_status', '')).strip().lower() == 'rejected':
            continue
        task   = str(row['platinum_prompt_no_cot']).strip()
        target = _extract_target(row['platinum_target']).strip()
        if not task or not target:
            continue
        items.append({
            'source':       name,
            'task':         task,
            'ground_truth': target,
        })
    return items


def load_all() -> Dict[str, List[Dict]]:
    result = {}
    for name in DATASET_FILES:
        print(f"Loading {name}...")
        items = load_dataset(name)
        result[name] = items
        print(f"  {len(items)} items")
    return result
