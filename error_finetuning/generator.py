"""
generator.py
============
Llama 3.1 8B Instruct로 Arithmetic Error 풀이 생성
"""

import re
import torch
from typing import Optional
from transformers import AutoTokenizer, AutoModelForCausalLM

from config import MODEL_NAME, SYSTEM_PROMPT


def load_model():
    print(f"Loading model: {MODEL_NAME} ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.bfloat16,
        device_map='auto',
    )
    model.eval()
    print(f"  Loaded ({model.config.num_hidden_layers} layers, "
          f"hidden_size={model.config.hidden_size})")
    return model, tokenizer


def generate_error_solution(
    task: str,
    model,
    tokenizer,
    max_new_tokens: int = 512,
    temperature: float = 0.9,
) -> Optional[str]:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": task},
    ]
    input_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    encoded = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
        output_ids = model.generate(
            encoded.input_ids,
            attention_mask=encoded.attention_mask,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output_ids[0][encoded.input_ids.shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()


def extract_final_number(text: str) -> Optional[float]:
    """생성된 풀이에서 마지막 숫자 추출 (풀이의 최종 답 추정)"""
    numbers = re.findall(r'=\s*([\-\d,\.\/]+)\s*$', text, re.MULTILINE)
    if not numbers:
        numbers = re.findall(r'[\-\d]+\.?\d*', text)
    if not numbers:
        return None
    last = numbers[-1].replace(',', '')
    try:
        if '/' in last:
            parts = last.split('/')
            return float(parts[0]) / float(parts[1])
        return float(last)
    except (ValueError, ZeroDivisionError):
        return None
