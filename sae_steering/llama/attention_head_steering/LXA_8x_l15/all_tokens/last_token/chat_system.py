"""
chat_system.py
==============
Llama 3.1 8B Instruct + LlamaScope SAE steering + system prompt

find_high_feature/chat_system.py의 Llama 버전.
Llama 3.1 8B IT는 system role을 공식 지원하므로
conversation의 첫 항목으로 {"role": "system", ...}을 추가.

실행 예시:
    # SE high steering + system prompt
    python chat_system.py --trait se --direction high --coeff 20

    # Steering 없이 system prompt만
    python chat_system.py --base_only --trait se --direction high

    # SE low + AS high
    python chat_system.py --trait se --direction low --trait2 as --direction2 high --coeff 15

대화 중 명령어:
    /reset          - 대화 이력 초기화 (system prompt 유지, steering 재적용)
    /coeff N        - steering coefficient 변경
    /status         - 현재 상태 확인
    /exit           - 종료
"""

import argparse
import os
import glob
import sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, TextStreamer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    MODEL_NAME, OUTPUT_DIR, TRAITS, TRAIT_NAMES, TRAIT_LABEL,
    DEFAULT_STEERING_COEFF, SAE_LAYER
)
from sae_steerer import SAESteerer, SAESteeringConfig


# ── System prompt 생성 ────────────────────────────────────


def build_system_prompt(active_traits: list) -> str:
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
    model, tokenizer, conversation, device,
    max_new_tokens=512, temperature=0.7, do_sample=True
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


def print_status(system_prompt, steering_configs, base_only):
    print("\n─── Current Status ───")
    print(f"  System prompt: \"{system_prompt}\"")
    if base_only or not steering_configs:
        print("  Steering: BASELINE (no steering)")
    else:
        for cfg, direction in steering_configs:
            sign = '+' if direction == 'high' else '-'
            print(f"  Steering: {TRAIT_NAMES[cfg.trait]} ({direction}) "
                  f"(coeff={sign}{cfg.coeff:.0f})")
    print("──────────────────────\n")


# ── 메인 ─────────────────────────────────────────────────


def main():
    parser = argparse.ArgumentParser(
        description="Chat with LlamaScope-steered Llama 3.1 8B IT + system prompt"
    )
    parser.add_argument("--model_name",     type=str,   default=MODEL_NAME)
    parser.add_argument("--trait",          type=str,   default=None, choices=TRAITS)
    parser.add_argument("--direction",      type=str,   default='high',
                        choices=['high', 'low'])
    parser.add_argument("--trait2",         type=str,   default=None, choices=TRAITS)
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
    parser.add_argument("--no_sample",      action="store_true")
    args = parser.parse_args()

    print("\n" + "="*60)
    print("LlamaScope SAE Steering Chat (Llama 3.1 8B IT)")
    print("="*60)

    active_traits = []
    if args.trait:
        active_traits.append((args.trait, args.direction))
    if args.trait2:
        active_traits.append((args.trait2, args.direction2))

    system_prompt = build_system_prompt(active_traits)
    print(f"\nSystem prompt: \"{system_prompt}\"")

    model, tokenizer = load_model(args.model_name, args.device, args.use_4bit)
    steerer = SAESteerer(model, tokenizer)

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

    def init_conversation():
        # Llama 3.1은 system role 지원 → 정상적으로 삽입
        return [{"role": "system", "content": system_prompt}]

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
                print("사용법: /coeff 20")
            continue

        conversation.append({"role": "user", "content": user_input})
        print("\nAssistant: ", end="", flush=True)

        try:
            response = generate_response(
                model=model, tokenizer=tokenizer,
                conversation=conversation, device=args.device,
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
