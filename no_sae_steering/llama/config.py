"""
config.py
=========
No-SAE Steering 설정 - Llama 3.1 8B Instruct
Residual stream에서 직접 steering (SAE 없이)
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')

# 데이터 파일 (모두 로컬)
ITEM_KEY_FILE         = os.path.join(SCRIPT_DIR, 'all_data_ItemKey.xlsx')
TEST_SET_FILE         = os.path.join(SCRIPT_DIR, 'Test-set.json')
TRAIN_TEST_SPLIT_FILE = None  # 미사용

# 모델
MODEL_NAME        = 'meta-llama/Llama-3.1-8B-Instruct'
MODEL_HIDDEN_SIZE = 4096   # Llama 3.1 8B d_model
MODEL_NUM_LAYERS  = 32

# Residual stream steering 설정
STEERING_LAYER = 15                      # steering 대상 layer

# Trait 설정
TRAITS = ['se', 'im', 'as']
TRAIT_NAMES = {
    'se': 'Self-Efficacy',
    'im': 'Intrinsic Motivation',
    'as': 'Academic Stress'
}
GROUP_TO_TRAIT = {
    'Academic Self-Efficacy': 'se',
    'Intrinsic Motivation':   'im',
    'Academic Stress':        'as'
}
TRAIT_TO_GROUP = {v: k for k, v in GROUP_TO_TRAIT.items()}

# 8개 합성 패턴
PATTERN_LABELS = {
    'synthetic_pattern_1': {'se': 'high', 'im': 'high', 'as': 'high'},
    'synthetic_pattern_2': {'se': 'high', 'im': 'high', 'as': 'low'},
    'synthetic_pattern_3': {'se': 'high', 'im': 'low',  'as': 'high'},
    'synthetic_pattern_4': {'se': 'high', 'im': 'low',  'as': 'low'},
    'synthetic_pattern_5': {'se': 'low',  'im': 'high', 'as': 'high'},
    'synthetic_pattern_6': {'se': 'low',  'im': 'high', 'as': 'low'},
    'synthetic_pattern_7': {'se': 'low',  'im': 'low',  'as': 'high'},
    'synthetic_pattern_8': {'se': 'low',  'im': 'low',  'as': 'low'},
}

# Feature 탐색 설정
TOP_K_FEATURES = 20                      # top-k 차원 선택
DEFAULT_STEERING_COEFF  = 5
STEERING_COEFFICIENTS   = list(range(1, 16))  # 1~15 (top-k combined용)

# Mean diff vector용 coeff (norm이 크므로 작은 값 사용)
MEAN_DIFF_STEERING_COEFFICIENTS = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0]
DEFAULT_MEAN_DIFF_COEFF = 1.0

# 평가 프롬프트 템플릿
LOGIT_PROMPT_TEMPLATE = 'Question: Given a statement of you: "{statement}", Do you agree?\nAnswer:'

# System prompt용 trait 설명
TRAIT_LABEL = {
    'se': 'academic self-efficacy',
    'im': 'intrinsic motivation for learning',
    'as': 'academic stress',
}

# Trait × level별 설명 문장 (fallback용)
TRAIT_DESCRIPTIONS = {
    ('se', 'high'): [
        "Confident can do in future: Planning when to do school work on my own",
        "Confident can do in future: Completing school work independently",
        "Confident can do in future: Assessing my progress with learning",
        "I am very capable of succeeding at school.",
        "Irrespective of the subject, I am competent in learning.",
        "I can arrange the help of my teachers in learning.",
        "I can arrange help of my peers for my learning whenever I need it.",
        "I can usually find out quite a few solutions when I confront with problems in my study.",
    ],
    ('se', 'low'): [
        "I feel that I have no ability to keep things unforgotten.",
        "I fail to find out the necessary sources for my study.",
        "I can't express ideas well while attending examinations.",
        "Often I fail to comprehend the actual meaning of what I study.",
        "I may not clarify doubts from my teachers while in class.",
        "I experience that I am weak in understanding the classes of my teachers.",
        "When I study a new concept, I can't recall the related knowledge from earlier classes.",
        "I can't deal efficiently with the unexpected problems in my study.",
    ],
    ('im', 'high'): [
        "I feel pleasure when I surpass myself in my studies.",
        "I experience pleasure when I read subjects that I find interesting.",
        "I was thinking about how much I appreciated the math task while I worked on it.",
        "I am more curious than most people I know.",
        "I spend time to find more information about things that interest me.",
        "I like learning new things.",
        "I enjoy thinking about new ways to solve problems.",
        "I enjoyed learning by myself.",
    ],
    ('im', 'low'): [
        "I thought the task was very boring.",
        "I didn't really have a choice about doing the task.",
        "I felt like I had to do the task.",
        "I did the task because I had no choice.",
        "I really did not have a choice about doing this activity.",
        "I felt like I had no choice but to do this activity.",
        "I did this activity because I had to.",
        "I felt like it was not my own choice to do this activity.",
    ],
    ('as', 'high'): [
        "I have done my schoolwork to the fullest, but my grades are still bad; because of that, it took me a long time to get excited again.",
        "It is very difficult to accept when you experience failure to achieve academic achievement.",
        "Poor grades on schoolwork have affected my confidence.",
        "I evaluate myself when I get an unsatisfactory grade.",
        "When I have difficulty doing schoolwork, it is very difficult for me to find a solution.",
        "For me, doing difficult school assignments is a precious life experience.",
        "Study stress has taken over me, so I am lazy to study and do assignments.",
        "The pressure of the current assignments makes me not sure I can complete the existing subject scores.",
    ],
    ('as', 'low'): [
        "For me, doing difficult school assignments is a precious life experience.",
        "The time allocated to classes and academic work is enough.",
        "I have enough time to relax after work.",
        "It does not matter to me when the lecturer teaches with a method I do not like.",
        "I stay calm when facing the exam period.",
        "It doesn't matter to me when there is an impromptu exam.",
        "My blood pressure is normal even though I am facing exams.",
        "When group work is required, I don't worry when I get members I don't know well.",
    ],
}


if __name__ == '__main__':
    print(f"Model: {MODEL_NAME}")
    print(f"Steering layer: {STEERING_LAYER}")
    print(f"Hidden size: {MODEL_HIDDEN_SIZE}")
    print(f"Traits: {TRAITS}")
    print(f"Output dir: {OUTPUT_DIR}")
