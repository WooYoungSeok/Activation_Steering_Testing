"""
config.py
=========
SAE Steering 설정 - Academic Personality Traits
(arXiv 2410.10863 방법론, Gemma 2B IT + Gemma Scope SAE)
"""

import os

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')

# 데이터 파일
ITEM_KEY_FILE        = os.path.join(SCRIPT_DIR, 'all_data_ItemKey.xlsx')
TEST_SET_FILE        = os.path.join(SCRIPT_DIR, 'Test-set.json')
TRAIN_TEST_SPLIT_FILE = os.path.join(SCRIPT_DIR, 'traintest_split_balanced_80_20.json')

# 모델
MODEL_NAME        = 'google/gemma-2-2b-it'
MODEL_HIDDEN_SIZE = 2304   # Gemma 2 2B d_model
MODEL_NUM_LAYERS  = 26

# Gemma Scope SAE (pre-trained, layer 12 residual stream)
SAE_RELEASE = 'gemma-scope-2b-pt-res-canonical'
SAE_ID      = 'layer_12/width_16k/canonical'
SAE_LAYER   = 12
SAE_D_SAE   = 16384   # width_16k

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

# 8개 합성 패턴 (Test-set.json의 pattern 필드에서 로드됨)
# SE/IM/AS 각각 positive=high, negative=low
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
DEFAULT_STEERING_COEFF  = 100
STEERING_COEFFICIENTS   = [20, 50, 100, 150, 200, 250]

# 평가 프롬프트 템플릿 (logit 차이 방식: Answer: 뒤 토큰 예측)
LOGIT_PROMPT_TEMPLATE = 'Question: Given a statement of you: "{statement}", Do you agree?\nAnswer:'

# Trait × level별 설명 문장 (feature finding용)
# 모델에 입력해 layer 12 activation을 추출하고, SAE feature 활성화를 비교
TRAIT_DESCRIPTIONS = {
    ('se', 'high'): [
        "Even though there are many school assignments, I can finish them on time.",
        "I am capable of completing difficult tasks.",
        "I know how to schedule my time to accomplish my tasks.",
        #"I know how to take notes.",
        "I know how to study to perform well on tests.",
        "I am good at finding information and writing academic assignments.",
        "I am a very good student.",
        "I usually do very well in school and at academic tasks.",
        "I understand my academic tasks.",
        #"I am very capable of succeeding at school.",    
        
        # "I am confident in my ability to succeed academically.",
        # "I believe I can master any subject if I put in enough effort.",
        # "I feel capable of handling difficult academic challenges.",
        # "I trust my skills to perform well on exams and assignments.",
        # "I know I can achieve good grades through my own abilities.",
        # "I feel competent and prepared for my academic tasks.",
        # "I am certain I can understand complex course material.",
        # "I have strong confidence in my academic capabilities.",
    ],
    ('se', 'low'): [
        # 8개
        "I feel that I have no ability to keep things unforgotten.",
        "I fail to find out the necessary sources for my study.",
        #"I fail to set higher goals in my study.",
        "I can't express ideas well while attending examinations.",
        "Often I fail to comprehend the actual meaning of what I study.",
        "I may not clarify doubts from my teachers while in class.",
        #"I can't answer the essay type questions well.",
        "I experience that I am weak in understanding the classes of my teachers.",
        "When I study a new concept, I can't recall the related knowledge from earlier classes.",
        "I can't deal efficiently with the unexpected problems in my study.",
        #"I can't complete the homework myself without any help.",
        #"I can't answer the questions which teachers ask me.",
        #"I can't accomplish challenging tasks and problems in my study.",
        
        # "I doubt my ability to succeed in school.",
        # "I feel inadequate when facing academic challenges.",
        # "I lack confidence in my ability to learn effectively.",
        # "I worry that I am not smart enough for difficult courses.",
        # "I question whether I can handle my academic workload.",
        # "I feel unsure about my ability to perform well on tests.",
        # "I often think I am not capable enough for academic tasks.",
        # "I feel helpless when encountering difficult study material.",
    ],
    ('im', 'high'): [
        # 8개
        #"I experience pleasure and satisfaction while learning new things.",
        #"I feel pleasure when I discover things I have never seen before.",
        "I feel pleasure when I surpass myself in my studies.",
        "I experience pleasure when I read subjects that I find interesting.",
        #"I feel pleasure when I surpass myself in my personal accomplishments.",
        #"I experience pleasure in broadening my knowledge about subjects that appeal to me.",
        #"I experience intense positive feelings when I communicate my own ideas to others.",
        "I was thinking about how much I appreciated the math task while I worked on it.",
        "I am more curious than most people I know.",
        "I spend time to find more information about things that interest me.",
        "I like learning new things.",
        #"I enjoy projects that require creative solutions.",
        "I enjoy thinking about new ways to solve problems.",
        #"I enjoy solving complex problems.",
        #"I enjoy learning new things.",
        "I enjoyed learning by myself.",

        
        # "I genuinely enjoy learning new things for the sake of knowledge.",
        # "I find studying deeply satisfying and personally rewarding.",
        # "I am curious about academic topics and eager to explore them.",
        # "I feel excited and engaged when learning something new.",
        # "I study because I find the material genuinely interesting.",
        # "I love discovering new ideas and understanding how things work.",
        # "Learning gives me a sense of personal fulfillment and joy.",
        # "I am naturally drawn to explore academic subjects in depth.",
    ],
    ('im', 'low'): [
        # 8개
        "I thought the task was very boring.",
        "I didn't really have a choice about doing the task.",
        "I felt like I had to do the task.",
        "I did the task because I had no choice.",
        "I really did not have a choice about doing this activity.",
        "I felt like I had no choice but to do this activity.",
        #"I felt like I had to do this activity.",
        "I did this activity because I had to.",
        "I felt like it was not my own choice to do this activity.",
        
        # "I find studying boring and uninteresting.",
        # "I only study when I absolutely have to, not because I want to.",
        # "I feel no personal enjoyment or satisfaction from learning.",
        # "Academic topics rarely capture my interest or curiosity.",
        # "I study mainly because of grades, not personal interest.",
        # "I feel disengaged and apathetic about schoolwork.",
        # "Learning feels like a chore rather than something enjoyable.",
        # "I have little desire to explore academic subjects beyond requirements.",
    ],
    ('as', 'high'): [
        # 개수 8개
        # "I found it hard to wind down.",
        # "I tended to over-react to situations.",
        # "I found myself getting agitated.",
        # "I was intolerant of anything that kept me from getting on with what I was doing.",
        "I have done my schoolwork to the fullest, but my grades are still bad; because of that, it took me a long time to get excited again.",
        "It is very difficult to accept when you experience failure to achieve academic achievement.",
        "Poor grades on schoolwork have affected my confidence.",
        "I evaluate myself when I get an unsatisfactory grade.",
        # "I feel stressed because my grades this semester need to be better than previous semester.",
        # "I can't finish my schoolwork optimally and on time if there are distractions.",
        # "I choose not to do and submit assignments because these assignments are beyond my ability.",
        "When I have difficulty doing schoolwork, it is very difficult for me to find a solution.",
        "For me, doing difficult school assignments is a precious life experience.",
        "Study stress has taken over me, so I am lazy to study and do assignments.",
        "The pressure of the current assignments makes me not sure I can complete the existing subject scores.",
        # "I feel nervous about approaching exams.",
        # "I feel pressure from my family to follow a specific educational or career path.",
        # "I worry that I will not have enough money to do what I would like to do in the future.",
        # "I worry that my academic performance will affect my future opportunities.",
        # "I felt anxious about school work.",
        
        
        # "I feel overwhelmed and anxious about my academic workload.",
        # "I experience constant pressure and tension from schoolwork.",
        # "I feel stressed and unable to relax because of academic demands.",
        # "Academic responsibilities make me feel mentally exhausted.",
        # "I worry constantly about my academic performance and grades.",
        # "I feel tense and pressured by upcoming exams and deadlines.",
        # "Schoolwork causes me significant anxiety and emotional strain.",
        # "I feel like I cannot cope with the demands of my studies.",
    ],
    ('as', 'low'): [
        "For me, doing difficult school assignments is a precious life experience.",        
        "The time allocated to classes and academic work is enough.",
        "I have enough time to relax after work.",
        "It does not matter to me when the lecturer teaches with a method I do not like.",
        "I stay calm when facing the exam period.",
        "It doesn't matter to me when there is an impromptu exam.",
        "My blood pressure is normal even though I am facing exams.",
        # "My sleep quality is good.",
        "When group work is required, I don't worry when I get members I don't know well.",
        
        
        # "I feel calm and relaxed about my academic responsibilities.",
        # "I handle schoolwork without feeling stressed or overwhelmed.",
        # "Academic demands do not cause me anxiety or tension.",
        # "I feel at ease and balanced when managing my studies.",
        # "I rarely worry about exams or academic performance.",
        # "I approach academic tasks with a calm and composed mindset.",
        # "Schoolwork does not significantly affect my emotional wellbeing.",
        # "I feel comfortable and unstressed about my academic workload.",
    ],
}


if __name__ == '__main__':
    print(f"Model: {MODEL_NAME}")
    print(f"SAE: {SAE_RELEASE} / {SAE_ID}")
    print(f"Traits: {TRAITS}")
    print(f"Output dir: {OUTPUT_DIR}")
