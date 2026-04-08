"""
config.py
=========
error_finetuning - Arithmetic Error 데이터 생성
Llama 3.1 8B Instruct → 오류 풀이 생성
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')

# 모델
MODEL_NAME = 'meta-llama/Llama-3.1-8B-Instruct'

# 데이터셋 파일 경로 (math_dataset/ 로컬 parquet)
MATH_DATASET_DIR = os.path.join(SCRIPT_DIR, 'math_dataset')
DATASET_FILES = {
    'gsm8k':      os.path.join(MATH_DATASET_DIR, 'gsm8k_add_task.parquet'),
    'svamp':      os.path.join(MATH_DATASET_DIR, 'svamp_add_task.parquet'),
    'multiarith': os.path.join(MATH_DATASET_DIR, 'multiarith_add_task.parquet'),
}

# 생성 목표 (실제 데이터셋 크기: gsm8k 300, svamp 300, multiarith 174 → 총 774)
TARGET_PER_DATASET = {
    'gsm8k':      300,
    'svamp':      300,
    'multiarith': 174,
}

SYSTEM_PROMPT = """You are an elementary school student solving math word problems. You make arithmetic mistakes — small errors like adding instead of subtracting, or miscalculating. Always show your reasoning step by step and end with "Answer: <number>"."""
