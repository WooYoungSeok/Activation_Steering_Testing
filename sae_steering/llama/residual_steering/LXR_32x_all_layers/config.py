"""
config.py
=========
SAE Steering 설정 - Llama 3.1 8B Instruct + LlamaScope
(find_high_feature/config.py의 Llama 버전)
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')

# 데이터 파일 (find_high_feature와 공유)
FIND_HIGH_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..', 'find_high_feature'))
ITEM_KEY_FILE         = os.path.join(FIND_HIGH_DIR, 'all_data_ItemKey.xlsx')
TEST_SET_FILE         = os.path.join(FIND_HIGH_DIR, 'Test-set.json')
TRAIN_TEST_SPLIT_FILE = os.path.join(FIND_HIGH_DIR, 'traintest_split_balanced_80_20.json')

# 모델
MODEL_NAME        = 'meta-llama/Llama-3.1-8B-Instruct'
MODEL_HIDDEN_SIZE = 4096   # Llama 3.1 8B d_model
MODEL_NUM_LAYERS  = 32

# LlamaScope SAE (attention output, 전 layer 탐색)
# HuggingFace: https://huggingface.co/fnlp/Llama3_1-8B-Base-LXA-8x
# LXA = attention output position (R=residual, A=attention, M=MLP, TC=transcoder)
# Note: LXA-32x는 inactive feature가 많아 비추천, 8x 사용
SAE_RELEASE = 'llama_scope_lxa_8x'     # SAELens registry name (attention output)
SAE_ID_TEMPLATE = 'l{layer}a_8x'       # layer별 SAE ID 템플릿
SAE_LAYERS  = list(range(32))           # 탐색 대상 layer (0~31)
SAE_D_SAE   = 32768                  # 8x expansion (4096 * 8 = 32k features)

def get_sae_id(layer: int) -> str:
    return SAE_ID_TEMPLATE.format(layer=layer)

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
TOP_K_FEATURES = 20
MAX_FEATURE_DENSITY = 0.01       # density 이하 feature만 선택
DEFAULT_STEERING_COEFF  = 5      # attention steering은 낮은 coeff부터 시작
STEERING_COEFFICIENTS   = [2, 3, 5, 7, 10, 15, 20]

# Feature density 파일 디렉토리 (layer별 .npz 파일)
# 각 layer의 density는 feature_density_l{layer}.npz 형태로 저장
DENSITY_DIR = os.path.join(SCRIPT_DIR, 'outputs', 'density')

def get_density_file(layer: int) -> str:
    return os.path.join(DENSITY_DIR, f'feature_density_l{layer}.npz')

# 평가 프롬프트 템플릿
LOGIT_PROMPT_TEMPLATE = 'Question: Given a statement of you: "{statement}", Do you agree?\nAnswer:'

# System prompt용 trait 설명
TRAIT_LABEL = {
    'se': 'academic self-efficacy',
    'im': 'intrinsic motivation for learning',
    'as': 'academic stress',
}

# Trait × level별 설명 문장 (find_high_feature/config.py와 동일)
TRAIT_DESCRIPTIONS = {
    ('se', 'high'): [
        # made by claude code
        # "I believe I can master even the most challenging subjects if I put in enough effort.",
        # "When I face a difficult academic problem, I am confident I can figure it out on my own.",
        # "I feel certain that I can understand the most complex material presented in my courses.",
        # "I am sure I can do an excellent job on the problems and tasks assigned for my classes.",
        # "I trust my ability to learn new academic skills quickly and effectively.",
        # "Even when coursework is tough, I know I have the strategies to succeed.",
        # "I am confident that I can perform well on exams, even under pressure.",
        # "I believe I have the intellectual ability to achieve top grades in any subject.",
        
        # OOD from additional survey items (not used in original find_high_feature config)
        "Confident can do in future: Planning when to do school work on my own",
        "Confident can do in future: Completing school work independently",
        "Confident can do in future: Assessing my progress with learning",
        "I am very capable of succeeding at school.",
        "Irrespective of the subject, I am competent in learning.",
        "I can arrange the help of my teachers in learning.",
        "I can arrange help of my peers for my learning whenever I need it.",
        "I can usually find out quite a few solutions when I confront with problems in my study.",
        
        # "Even though there are many school assignments, I can finish them on time.",
        # "I am capable of completing difficult tasks.",
        # "I know how to schedule my time to accomplish my tasks.",
        # "I know how to study to perform well on tests.",
        # "I am good at finding information and writing academic assignments.",
        # "I am a very good student.",
        # "I usually do very well in school and at academic tasks.",
        # "I understand my academic tasks.",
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
    print(f"SAE: {SAE_RELEASE}")
    print(f"SAE layers: {SAE_LAYERS[0]}~{SAE_LAYERS[-1]}, d_sae: {SAE_D_SAE}, d_model: {MODEL_HIDDEN_SIZE}")
    print(f"SAE ID example: {get_sae_id(15)}")
    print(f"Traits: {TRAITS}")
    print(f"Output dir: {OUTPUT_DIR}")
