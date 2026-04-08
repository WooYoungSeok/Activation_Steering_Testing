"""
chat_system.py
==============
System prompt이 추가된 SAE-steered Gemma 2B IT 인터랙티브 대화

System prompt 형식:
    "You are a student with {high/low} {trait description}, NOT a tutor or advisor."

실행 예시:
    # SE high로 steering + system prompt
    python chat_system.py --trait se --direction high --coeff 450

    # SE low
    python chat_system.py --trait se --direction low --coeff 450

    # 두 trait 동시 (SE high + AS low)
    python chat_system.py --trait se --direction high --trait2 as --direction2 low --coeff 200

    # Steering 없이 system prompt만
    python chat_system.py --base_only --trait se --direction high

대화 중 명령어:
    /reset          - 대화 이력 초기화 (system prompt 유지, steering 재적용)
    /coeff N        - steering coefficient 변경 (예: /coeff 200)
    /status         - 현재 steering + system prompt 상태 확인
    /exit, /quit    - 종료
"""

import argparse
import os
import glob
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_NAME, OUTPUT_DIR, TRAITS, TRAIT_NAMES,
    DEFAULT_STEERING_COEFF, SAE_LAYER
)
from sae_steerer import SAESteerer, SAESteeringConfig

# trait → system prompt용 설명 문구
TRAIT_LABEL = {
    'se': 'academic self-efficacy',
    'im': 'intrinsic motivation for learning',
    'as': 'academic stress',
}


# ── System prompt 생성 ────────────────────────────────────


def build_system_prompt(active_traits: list) -> str:
    """
    active_traits: [(trait, direction), ...]
    예) [('se', 'high'), ('as', 'low')]
    → "You are a student with high academic self-efficacy and low academic stress,
       NOT a tutor or advisor."
    """
    if not active_traits:
        return "You are a student, NOT a tutor or advisor."

    parts = [f"{direction} {TRAIT_LABEL[trait]}" for trait, direction in active_traits]
    trait_str = " and ".join(parts)
    return f"You are a student with {trait_str}, NOT a tutor or advisor."


# ── 모델 로드 ─────────────────────────────────────────────


def load_model(model_name: str, device: str = 'cuda', use_4bit: bool = False):
    print(f"Loading model: {model_name} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type='nf4'
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            quantization_config=bnb_config,
            device_map='auto',
            torch_dtype=torch.bfloat16
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.bfloat16,
            device_map='auto'
        )
    model.eval()
    print(f"  Loaded ({model.config.num_hidden_layers} layers, "
          f"hidden_size={model.config.hidden_size})")
    return model, tokenizer


# ── Vector 파일 탐색 ──────────────────────────────────────


def find_latest_vector_file(output_dir: str, trait: str) -> str:
    pattern = os.path.join(output_dir, f"sae_vectors_{trait}_*.pt")
    files = glob.glob(pattern)
    if not files:
        return None
    return max(files, key=lambda f: os.path.basename(f))


def load_vector(vector_file: str) -> dict:
    data = torch.load(vector_file, map_location='cpu', weights_only=True)
    print(f"  Loaded: {os.path.basename(vector_file)}")
    print(f"  Trait: {data['trait']}, Features: {len(data['feature_indices'])}, "
          f"Vector norm: {data['combined_vector'].norm().item():.4f}")
    return data


# ── Steering 설정 ─────────────────────────────────────────


def build_config(vector_data: dict, coeff: float) -> SAESteeringConfig:
    return SAESteeringConfig(
        trait=vector_data['trait'],
        feature_indices=vector_data['feature_indices'],
        combined_vector=vector_data['combined_vector'],
        coeff=coeff,
        layer=SAE_LAYER
    )


# ── 생성 ─────────────────────────────────────────────────


def generate_response(
    model,
    tokenizer,
    conversation: list,
    device: str,
    max_new_tokens: int = 512,
    temperature: float = 0.7,
    do_sample: bool = True,
) -> str:
    input_text = tokenizer.apply_chat_template(
        conversation,
        tokenize=False,
        add_generation_prompt=True
    )
    input_ids = tokenizer(input_text, return_tensors="pt").input_ids.to(device)

    streamer = TextStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

    with torch.no_grad():
        output_ids = model.generate(
            input_ids,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else 1.0,
            streamer=streamer,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][input_ids.shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ── 상태 출력 ─────────────────────────────────────────────


def print_status(system_prompt: str, steering_configs: list, base_only: bool):
    print("\n─── Current Status ───")
    print(f"  System prompt: \"{system_prompt}\"")
    if base_only or not steering_configs:
        print("  Steering: BASELINE (no steering)")
    else:
        for cfg, direction in steering_configs:
            sign = '+' if direction == 'high' else '-'
            print(f"  Steering: {TRAIT_NAMES[cfg.trait]} ({cfg.trait.upper()}) "
                  f"{direction} (coeff={sign}{cfg.coeff:.0f})")
    print("──────────────────────\n")


# ── 메인 ─────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Chat with SAE-steered Gemma 2B IT + system prompt"
    )
    parser.add_argument("--model_name",     type=str,   default=MODEL_NAME)
    parser.add_argument("--trait",          type=str,   default=None, choices=TRAITS,
                        help="첫 번째 trait (system prompt + steering에 사용)")
    parser.add_argument("--direction",      type=str,   default='high',
                        choices=['high', 'low'])
    parser.add_argument("--trait2",         type=str,   default=None, choices=TRAITS,
                        help="두 번째 trait (선택)")
    parser.add_argument("--direction2",     type=str,   default='high',
                        choices=['high', 'low'])
    parser.add_argument("--coeff",          type=float, default=DEFAULT_STEERING_COEFF)
    parser.add_argument("--base_only",      action="store_true",
                        help="Steering 없이 system prompt만 적용")
    parser.add_argument("--device",         type=str,   default="cuda")
    parser.add_argument("--use_4bit",       action="store_true")
    parser.add_argument("--output_dir",     type=str,   default=OUTPUT_DIR)
    parser.add_argument("--max_new_tokens", type=int,   default=512)
    parser.add_argument("--temperature",    type=float, default=0.7)
    parser.add_argument("--no_sample",      action="store_true",
                        help="Greedy decoding (do_sample=False)")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("SAE Steering Chat (with system prompt)")
    print("="*60)

    # active_traits: system prompt와 steering 모두에 사용
    active_traits = []
    if args.trait:
        active_traits.append((args.trait, args.direction))
    if args.trait2:
        active_traits.append((args.trait2, args.direction2))

    # System prompt 생성
    system_prompt = build_system_prompt(active_traits)
    print(f"\nSystem prompt: \"{system_prompt}\"")

    # 모델 로드
    model, tokenizer = load_model(args.model_name, args.device, args.use_4bit)
    steerer = SAESteerer(model, tokenizer)

    # Steering 설정
    steering_configs = []
    if not args.base_only and active_traits:
        print("\nLoading SAE feature vectors...")
        for trait, direction in active_traits:
            vf = find_latest_vector_file(args.output_dir, trait)
            if vf is None:
                print(f"  ERROR: No vector file for '{trait}'. "
                      f"Run main_find_features.py first.")
                sys.exit(1)
            vdata = load_vector(vf)
            cfg = build_config(vdata, coeff=args.coeff)
            steering_configs.append((cfg, direction))

    def apply_all_steering():
        steerer.reset()
        for cfg, direction in steering_configs:
            steerer.apply_steering(cfg, direction=direction)

    if not args.base_only:
        apply_all_steering()

    print_status(system_prompt, steering_configs, args.base_only)

    print("대화를 시작합니다. 명령어: /reset /coeff N /status /exit")
    print("─"*60)

    # 대화 이력 초기화 함수
    # Gemma 2는 system role 미지원 → system prompt를 첫 user 메시지 앞에 삽입
    def init_conversation():
        return []

    conversation = init_conversation()
    current_coeff = args.coeff

    while True:
        try:
            user_input = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n종료합니다.")
            break

        if not user_input:
            continue

        # ── 명령어 처리 ──────────────────────────────
        if user_input.lower() in ['/exit', '/quit', '종료', 'exit', 'quit']:
            print("종료합니다.")
            break

        if user_input.lower() == '/reset':
            conversation = init_conversation()
            if not args.base_only:
                apply_all_steering()
            print("[대화 이력 초기화됨 (system prompt 유지)]")
            continue

        if user_input.lower() == '/status':
            print_status(system_prompt, steering_configs, args.base_only)
            continue

        if user_input.lower().startswith('/coeff '):
            try:
                new_coeff = float(user_input.split()[1])
                current_coeff = new_coeff
                steering_configs = [
                    (SAESteeringConfig(
                        trait=cfg.trait,
                        feature_indices=cfg.feature_indices,
                        combined_vector=cfg.combined_vector,
                        coeff=current_coeff,
                        layer=cfg.layer
                    ), direction)
                    for cfg, direction in steering_configs
                ]
                if not args.base_only:
                    apply_all_steering()
                print(f"[Coefficient → {current_coeff:.0f}]")
            except (ValueError, IndexError):
                print("사용법: /coeff 200")
            continue

        # ── 응답 생성 ─────────────────────────────────
        # 첫 번째 메시지에 system prompt 삽입 (Gemma는 system role 미지원)
        content = f"{system_prompt}\n\n{user_input}" if not conversation else user_input
        conversation.append({"role": "user", "content": content})
        print("\nAssistant: ", end="", flush=True)

        try:
            response = generate_response(
                model=model,
                tokenizer=tokenizer,
                conversation=conversation,
                device=args.device,
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                do_sample=not args.no_sample,
            )
        except Exception as e:
            print(f"\n[Error during generation: {e}]")
            conversation.pop()
            continue

        conversation.append({"role": "assistant", "content": response})
        print()

    steerer.reset()


if __name__ == '__main__':
    main()
