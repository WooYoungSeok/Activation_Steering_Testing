# 별도 터미널에서 실행
import pickle
with open('pas_pilot_by_claude/llama_3b_codes/outputs/interventions_as_sp_20260304_162632.pkl', 'rb') as f:
    inv = pickle.load(f)
for layer, heads in inv.items():
    for head_idx, direction, sigma in heads:
        print(f"{layer} head {head_idx}: sigma={sigma:.6f}")
