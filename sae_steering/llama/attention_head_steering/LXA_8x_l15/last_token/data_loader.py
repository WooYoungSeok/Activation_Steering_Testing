"""
data_loader.py
==============
설문 데이터 로드 (find_high_feature/data_loader.py와 동일, llama config 사용)

데이터 파일은 find_high_feature/와 공유:
  - all_data_ItemKey.xlsx
  - Test-set.json
  - traintest_split_balanced_80_20.json
"""

import json
import pandas as pd
from dataclasses import dataclass
from typing import Dict, List, Optional

from config import (
    ITEM_KEY_FILE, TEST_SET_FILE, TRAIN_TEST_SPLIT_FILE,
    GROUP_TO_TRAIT, TRAITS, TRAIT_NAMES
)


@dataclass
class Statement:
    item_id: int
    text: str
    trait: str    # 'se', 'im', 'as'
    key: int      # +1 or -1
    facet: str


@dataclass
class Sample:
    case: str
    pattern: Dict[str, str]
    responses: Dict[int, int]

    def get_trait_level(self, trait: str) -> str:
        trait_upper = trait.upper()
        pattern_val = self.pattern.get(trait_upper, 'positive')
        return 'high' if pattern_val == 'positive' else 'low'


def load_item_keys(filepath: str = ITEM_KEY_FILE) -> Dict[int, Statement]:
    df = pd.read_excel(filepath)
    df.columns = [str(c).strip() for c in df.columns]

    items = {}
    for _, row in df.iterrows():
        try:
            item_id = int(row['Full#'])
            sign_str = str(row.get('Sign', '+')).strip()
            key = +1 if sign_str.startswith('+') else -1
            facet = str(row.get('Facet', '')).strip()
            trait = GROUP_TO_TRAIT.get(facet, None)
            if trait is None:
                key_col = str(row.get('Key', '')).strip()
                trait = GROUP_TO_TRAIT.get(key_col, None)
            if trait is None:
                continue
            text = str(row.get('Item', '')).strip()
            if not text:
                continue
            items[item_id] = Statement(
                item_id=item_id, text=text, trait=trait, key=key, facet=facet
            )
        except (ValueError, TypeError, KeyError):
            continue

    return items


def load_samples(filepath: str = TEST_SET_FILE) -> List[Sample]:
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    samples = []
    for entry in data:
        case = entry.get('case', '')
        pattern = entry.get('pattern', {})
        responses = {}
        for k, v in entry.items():
            if k.startswith('i') and k[1:].isdigit():
                try:
                    responses[int(k[1:])] = int(v)
                except (ValueError, TypeError):
                    pass
        samples.append(Sample(case=case, pattern=pattern, responses=responses))

    return samples


def load_train_test_split(filepath: str = TRAIN_TEST_SPLIT_FILE) -> Dict:
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def get_trait_indices(
    filepath: str = TRAIN_TEST_SPLIT_FILE,
    trait: Optional[str] = None
) -> Dict[str, Dict]:
    split = load_train_test_split(filepath)
    by_group = split.get('by_group', {})

    result = {}
    for group_name, group_data in by_group.items():
        t = GROUP_TO_TRAIT.get(group_name)
        if t is None:
            continue
        result[t] = {
            'train': group_data.get('train_ids', []),
            'test':  group_data.get('test_ids', [])
        }

    if trait is not None:
        return {trait: result[trait]}
    return result


def get_test_items_for_trait(
    items: Dict[int, Statement],
    trait: str,
    test_indices: List[int]
) -> List[Statement]:
    return [
        items[idx] for idx in test_indices
        if idx in items and items[idx].trait == trait
    ]


def get_sample_description(sample: Sample) -> str:
    parts = []
    for trait in ['SE', 'IM', 'AS']:
        val = sample.pattern.get(trait, '?')
        level = 'high' if val == 'positive' else 'low'
        parts.append(f"{trait}:{level}")
    return ', '.join(parts)


if __name__ == '__main__':
    items = load_item_keys()
    print(f"Loaded {len(items)} items")
    samples = load_samples()
    print(f"Loaded {len(samples)} samples")
    for s in samples:
        print(f"  {s.case}: {get_sample_description(s)}")
    indices = get_trait_indices()
    for t, idx in indices.items():
        print(f"  {TRAIT_NAMES[t]}: {len(idx['train'])} train, {len(idx['test'])} test")
