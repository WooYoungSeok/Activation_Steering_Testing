"""
config.py
=========
no_sae_steering - Llama 3.1 8B Instruct
SAE 없이 residual stream activation 차이 벡터로 직접 steering
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')

# 데이터 파일 (no_sae_steering/ 내 복사본)
ITEM_KEY_FILE         = os.path.join(SCRIPT_DIR, 'all_data_ItemKey.xlsx')
TEST_SET_FILE         = os.path.join(SCRIPT_DIR, 'Test-set.json')
TRAIN_TEST_SPLIT_FILE = os.path.join(SCRIPT_DIR, 'traintest_split_balanced_80_20.json')

# 모델
MODEL_NAME        = 'meta-llama/Llama-3.1-8B-Instruct'
MODEL_HIDDEN_SIZE = 4096
MODEL_NUM_LAYERS  = 32

# Activation steering 설정
# mean(high_acts) - mean(low_acts)를 layer 15 residual stream에서 추출
STEERING_LAYER = 15   # 32층 중 15번 (전체의 ~46%)

# Coeff: raw difference vector에 곱하는 스칼라
# steering_vector norm ≈ 수십~수백 수준이므로 Gemma SAE coeff보다 훨씬 작게 설정
DEFAULT_STEERING_COEFF = 15
STEERING_COEFFICIENTS  = [5, 10, 15, 20, 30, 50]

# 평가 프롬프트
LOGIT_PROMPT_TEMPLATE = 'Question: Given a statement of you: "{statement}", Do you agree?\nAnswer:'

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

# System prompt용 trait 설명
TRAIT_LABEL = {
    'se': 'academic self-efficacy',
    'im': 'intrinsic motivation for learning',
    'as': 'academic stress',
}

# 생성 기본값
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_TEMPERATURE    = 0.7

# Trait × level별 설명 문장 (sae_steering/llama/find_high_feature/config.py와 동일)
TRAIT_DESCRIPTIONS = {
    ('se', 'high'): [
        "Even though there are many school assignments, I can finish them on time.",
        "I am capable of completing difficult tasks.",
        "I know how to schedule my time to accomplish my tasks.",
        "I know how to study to perform well on tests.",
        "I am good at finding information and writing academic assignments.",
        "I am a very good student.",
        "I usually do very well in school and at academic tasks.",
        "I understand my academic tasks.",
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
    print(f"Steering layer: {STEERING_LAYER}, d_model: {MODEL_HIDDEN_SIZE}")
    print(f"Default coeff: {DEFAULT_STEERING_COEFF}")
    print(f"Output dir: {OUTPUT_DIR}")
