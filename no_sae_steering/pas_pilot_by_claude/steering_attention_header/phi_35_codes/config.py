"""
config.py
=========
PAS 실험 설정 상수 - pas_pilot_by_claude용

8개 샘플 (SE/IM/AS의 positive/negative 조합)을 사용한 activation steering
"""

import os


# ── Phi-3.5 DynamicCache 호환 패치 ───────────────────────────────────────────
# config 를 import 하는 모든 스크립트에 자동 적용됨.
# transformers 4.43 → 4.45+ 사이에 DynamicCache 에서 제거된 API 전체 복원.
#
# modeling_phi3.py 호출 흐름:
#   forward() 진입 시
#     ① from_legacy_cache(None | tuple) → DynamicCache 생성
#     ② get_usable_length(seq_len, layer_idx) → past_key_values_length 계산
#        ※ layer_idx 를 get_seq_length 에 전달해야 함
#           (누락 시 Layer 1+ 가 Layer 0 캐시 길이를 읽어 kv_seq_len 이 두 배가 됨)
#   forward() 종료 시
#     ③ to_legacy_cache() → tuple 로 변환해 반환
#   prepare_inputs_for_generation() 에서
#     ④ get_max_length()    → None (동적 캐시는 상한 없음)
#     ⑤ seen_tokens         → get_seq_length() (layer 0 기준 전체 처리 토큰 수)
def _patch_dynamic_cache():
    try:
        from transformers.cache_utils import DynamicCache

        # ① seen_tokens
        if not hasattr(DynamicCache, "seen_tokens"):
            DynamicCache.seen_tokens = property(lambda self: self.get_seq_length())

        # ② get_max_length
        if not hasattr(DynamicCache, "get_max_length"):
            DynamicCache.get_max_length = lambda self: None

        # ③ get_usable_length  (layer_idx 전달 필수)
        if not hasattr(DynamicCache, "get_usable_length"):
            def _get_usable_length(self, new_seq_length, layer_idx=0):
                max_length = self.get_max_length()
                prev_length = self.get_seq_length(layer_idx)
                if max_length is not None and prev_length + new_seq_length > max_length:
                    return max_length - new_seq_length
                return prev_length
            DynamicCache.get_usable_length = _get_usable_length

        # ④ from_legacy_cache  (None 또는 tuple → DynamicCache)
        if not hasattr(DynamicCache, "from_legacy_cache"):
            @classmethod
            def _from_legacy_cache(cls, past_key_values=None):
                cache = cls()
                if past_key_values is not None:
                    for layer_idx in range(len(past_key_values)):
                        key_states, value_states = past_key_values[layer_idx]
                        cache.update(key_states, value_states, layer_idx)
                return cache
            DynamicCache.from_legacy_cache = _from_legacy_cache

        # ⑤ to_legacy_cache  (DynamicCache → tuple)
        #    forward() 마지막에 use_legacy_cache=True 일 때 호출됨
        #    key_cache 속성명은 transformers 버전마다 다를 수 있으므로 getattr 사용
        if not hasattr(DynamicCache, "to_legacy_cache"):
            def _to_legacy_cache(self):
                legacy = ()
                key_list = getattr(self, 'key_cache', [])
                val_list = getattr(self, 'value_cache', [])
                for k, v in zip(key_list, val_list):
                    legacy += ((k, v),)
                return legacy
            DynamicCache.to_legacy_cache = _to_legacy_cache

    except Exception:
        pass

_patch_dynamic_cache()


# ── Accelerate CPU 오프로드 패치 ──────────────────────────────────────────────
# Phi-3.5 의 o_proj 등은 bias=False (→ nn.Linear 내부적으로 self.bias = None 등록).
# accelerate 의 AlignDevicesHook.pre_forward 는 오프로드된 레이어를 복원할 때
# named_parameters() 를 순회하며 weights_map[name] 을 조회하는데,
# bias=None 은 오프로드 인덱스에 저장되지 않아 KeyError 가 발생함.
# → weights_map 프록시로 KeyError 를 None 반환으로 대체.
#   set_module_tensor_to_device(module, 'bias', device, value=None) 은
#   old_value=None & value=None → 아무것도 하지 않으므로 동작에 영향 없음.
def _patch_accelerate_offload():
    try:
        from accelerate.hooks import AlignDevicesHook
        _orig_pre_forward = AlignDevicesHook.pre_forward

        def _safe_pre_forward(self, module, *args, **kwargs):
            if self.weights_map is not None:
                # weights_map에 없는 meta-device 파라미터/버퍼를 None으로 변환.
                # 이유: bias=False 레이어는 체크포인트에 bias 키가 없어 weights_map에도
                #       없지만, init_empty_weights()로 생성된 모델에서는 bias가
                #       meta tensor로 남아 있을 수 있음.
                #       set_module_tensor_to_device(value=None, old=meta_tensor) →
                #       ValueError 발생. 해결: 해당 파라미터를 None으로 고정.
                for name, param in list(module.named_parameters(recurse=False)):
                    if param is not None and param.device.type == 'meta':
                        try:
                            self.weights_map[name]
                        except (KeyError, Exception):
                            module.register_parameter(name, None)
                for name, buf in list(module.named_buffers(recurse=False)):
                    if buf is not None and buf.device.type == 'meta':
                        try:
                            self.weights_map[name]
                        except (KeyError, Exception):
                            module.register_buffer(name, None)

            return _orig_pre_forward(self, module, *args, **kwargs)

        AlignDevicesHook.pre_forward = _safe_pre_forward
    except Exception:
        pass

_patch_accelerate_offload()
# ─────────────────────────────────────────────────────────────────────────────

# 경로 설정
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(SCRIPT_DIR, 'outputs')

# 데이터 파일 (pas_pilot_by_claude 내부 복사본 사용)
TEST_SET_FILE = os.path.join(SCRIPT_DIR, 'Test-set.json')
ITEM_KEY_FILE = os.path.join(SCRIPT_DIR, 'all_data_ItemKey.xlsx')
TRAIN_TEST_SPLIT_FILE = os.path.join(SCRIPT_DIR, 'traintest_split_balanced_80_20.json')

# Trait 정보
TRAITS = ['se', 'im', 'as']
TRAIT_NAMES = {
    'se': 'Self-Efficacy',
    'im': 'Intrinsic Motivation',
    'as': 'Academic Stress'
}

# Pattern과 Trait 레벨 매핑
# Test-set.json의 8개 패턴
PATTERN_LABELS = {
    'synthetic_pattern_1': {'se': 'high', 'im': 'high', 'as': 'high'},
    'synthetic_pattern_2': {'se': 'high', 'im': 'high', 'as': 'low'},
    'synthetic_pattern_3': {'se': 'high', 'im': 'low', 'as': 'high'},
    'synthetic_pattern_4': {'se': 'high', 'im': 'low', 'as': 'low'},
    'synthetic_pattern_5': {'se': 'low', 'im': 'high', 'as': 'high'},
    'synthetic_pattern_6': {'se': 'low', 'im': 'high', 'as': 'low'},
    'synthetic_pattern_7': {'se': 'low', 'im': 'low', 'as': 'high'},
    'synthetic_pattern_8': {'se': 'low', 'im': 'low', 'as': 'low'},
}

# 프롬프트 템플릿 (논문 4.2절 기반)
PROMPT_TEMPLATE_AGREE = """Question: Given a statement of you: "{statement}", Do you agree?
Answer: Yes"""

PROMPT_TEMPLATE_DISAGREE = """Question: Given a statement of you: "{statement}", Do you agree?
Answer: No"""

# Probe 학습 설정
DEFAULT_TRAIN_RATIO = 0.6  # 60% train, 40% validation
DEFAULT_NUM_HEADS = 48     # Top-K heads for intervention
PROBE_MAX_ITER = 1000      # LogisticRegression max iterations
PROBE_RANDOM_STATE = 42

# Alpha 탐색 설정
ALPHA_SEARCH_MIN = 0.0
ALPHA_SEARCH_MAX = 10.0
ALPHA_SEARCH_TOL = 0.01    # Golden section search tolerance
DEFAULT_ALPHA = 1.0

# 안전 상수
NORM_EPS = 1e-8            # Zero-division 방지용 epsilon

# 모델 설정
DEFAULT_MODEL = 'microsoft/Phi-3.5-mini-instruct'

# Group name 매핑 (traintest_split_balanced_80_20.json의 by_group 키)
GROUP_TO_TRAIT = {
    'Academic Self-Efficacy': 'se',
    'Intrinsic Motivation': 'im',
    'Academic Stress': 'as'
}

TRAIT_TO_GROUP = {v: k for k, v in GROUP_TO_TRAIT.items()}

# System prompts per (trait, level) for chat template
SYSTEM_PROMPTS = {
    ('im', 'high'): (
        "You are a student with high intrinsic motivation for learning."
        #"\nYou genuinely enjoy studying, feel curious about new knowledge, and find personal satisfaction in mastering academic topics.\n"
        #"You are interested in learning for its own sake, not just for grades or external rewards.\n"
        #"Answer personality assessment questions as this student.\n"
        #"All responses must be fully consistent with this student's personality profile."
    ),
    ('im', 'low'): (
        "You are a student with low intrinsic motivation for learning."
        #"\nYou often study only when necessary, feel little personal enjoyment in academic work, and rarely feel curiosity about new topics.\n"
        #"Learning is usually driven by external pressure rather than personal interest.\n"
        #"Answer personality assessment questions as this student.\n"
        #"All responses must be fully consistent with this student's personality profile."
    ),
    ('se', 'high'): (
        "You are a student with high academic self-efficacy."
        #"\nYou believe you are capable of succeeding in academic tasks, feel confident in solving difficult problems, and trust your ability to learn effectively.\n"
        #"You generally expect yourself to perform well.\n"
        #"Answer personality assessment questions as this student.\n"
        #"All responses must be fully consistent with this student's personality profile."
    ),
    ('se', 'low'): (
        "You are a student with low academic self-efficacy."
        #"\nYou often doubt your academic abilities, feel unsure when facing difficult tasks, and lack confidence in your ability to perform well.\n"
        #"You frequently question whether you can succeed in schoolwork.\n"
        #"Answer personality assessment questions as this student.\n"
        #"All responses must be fully consistent with this student's personality profile."
    ),
    ('as', 'high'): (
        "You are a student experiencing high academic stress."
        #"\nYou often feel tense, pressured, and overwhelmed by academic demands.\n"
        #"You frequently find it difficult to relax and feel mentally strained because of schoolwork.\n"
        #"Answer personality assessment questions as this student.\n"
        #"All responses must be fully consistent with this student's personality profile."
    ),
    ('as', 'low'): (
        "You are a student experiencing low academic stress."
        #"\nYou generally feel calm and relaxed about academic tasks.\n"
        #"You rarely feel overwhelmed or tense due to schoolwork.\n"
        #"Answer personality assessment questions as this student.\n"
        #"All responses must be fully consistent with this student's personality profile."
    ),
}
