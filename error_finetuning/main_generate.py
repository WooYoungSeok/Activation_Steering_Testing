"""
main_generate.py
================
Negative Sign Error 데이터 생성 파이프라인 (비동기)

실행:
    python main_generate.py

    # 특정 데이터셋만
    python main_generate.py --dataset gsm8k

    # 소량 테스트
    python main_generate.py --target 30
"""

import argparse
import asyncio
import os
import json
import random
from datetime import datetime
from tqdm.asyncio import tqdm

from config import OUTPUT_DIR, TARGET_PER_DATASET, CONCURRENT_REQUESTS
from data_loader import load_all
from generator import generate_error_solution
from validator import validate


def sample_problems(all_data: dict, targets: dict) -> dict:
    sampled = {}
    for name, items in all_data.items():
        n = targets.get(name, 0)
        sampled[name] = random.sample(items, min(n, len(items)))
        print(f"  {name}: {len(sampled[name])} problems sampled")
    return sampled


async def process_item(item: dict, semaphore: asyncio.Semaphore) -> dict | None:
    """단일 문제 비동기 처리: 생성 → 검증"""
    solution = await generate_error_solution(item['task'], semaphore)
    if solution is None:
        return None

    item['error_solution'] = solution

    if not validate(item):
        return None

    return item


async def run_generation(problems: list, semaphore: asyncio.Semaphore, desc: str = '') -> list:
    """전체 문제 목록을 비동기로 동시 처리"""
    tasks = [process_item(item, semaphore) for item in problems]

    results   = []
    filtered  = 0

    for coro in tqdm(asyncio.as_completed(tasks), total=len(tasks), desc=desc):
        result = await coro
        if result is None:
            filtered += 1
        else:
            results.append(result)

    print(f"  Generated: {len(results)}, Filtered out: {filtered}")
    return results


def save_results(results: list, timestamp: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # JSON (분석용)
    json_file = os.path.join(OUTPUT_DIR, f"negative_sign_errors_{timestamp}.json")
    with open(json_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # 통계
    by_source = {}
    for item in results:
        src = item['source']
        by_source[src] = by_source.get(src, 0) + 1

    stats = {
        'timestamp': timestamp,
        'total':     len(results),
        'by_source': by_source,
    }
    stats_file = os.path.join(OUTPUT_DIR, f"stats_{timestamp}.json")
    with open(stats_file, 'w', encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    print(f"\nSaved:")
    print(f"  JSON:  {json_file}")
    print(f"  Stats: {stats_file}")


async def main_async(args):
    print(f"\n{'#'*60}")
    print("Negative Sign Error Data Generation (async)")
    print(f"{'#'*60}")

    print("\nLoading datasets...")
    all_data = load_all()

    # 샘플링 목표 계산
    if args.target is not None:
        total_default = sum(TARGET_PER_DATASET.values())
        ratio = args.target / total_default
        targets = {k: max(1, int(v * ratio)) for k, v in TARGET_PER_DATASET.items()}
    else:
        targets = TARGET_PER_DATASET.copy()

    if args.dataset:
        targets = {args.dataset: targets.get(args.dataset, 100)}

    print(f"\nSampling targets: {targets}")
    sampled = sample_problems(all_data, targets)

    semaphore   = asyncio.Semaphore(CONCURRENT_REQUESTS)
    timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
    all_results = []

    for dataset_name, problems in sampled.items():
        print(f"\n{'='*60}")
        print(f"Generating for: {dataset_name.upper()} ({len(problems)} problems)")
        print(f"{'='*60}")
        results = await run_generation(problems, semaphore, desc=f"  {dataset_name}")
        all_results.extend(results)

    print(f"\n{'='*60}")
    print(f"Total generated: {len(all_results)}")
    save_results(all_results, timestamp)

    print(f"\n{'#'*60}")
    print("Generation Complete!")
    print(f"{'#'*60}")
    by_source = {}
    for item in all_results:
        by_source[item['source']] = by_source.get(item['source'], 0) + 1
    for src, count in by_source.items():
        print(f"  {src}: {count}")
    print(f"  Total: {len(all_results)}")


def main():
    parser = argparse.ArgumentParser(
        description="Negative Sign Error Data Generation Pipeline (async)"
    )
    parser.add_argument("--dataset", type=str, default=None,
                        choices=['gsm8k', 'svamp', 'multiarith'])
    parser.add_argument("--target",  type=int, default=None)
    parser.add_argument("--seed",    type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    asyncio.run(main_async(args))


if __name__ == '__main__':
    main()
