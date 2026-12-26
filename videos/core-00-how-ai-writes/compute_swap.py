"""A small check for 'How AI writes' (added 2026-12-24 for the facts audit): do the earlier words 'poured' and 'cup'
really shape the model's odds for the next token? Same model and loading as compute.py (Qwen/Qwen3.5-0.8B, float32,
plain next-token predictor, no chat template). One word of the video's sentence is swapped at a time.
Run: HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 python compute_swap.py  -> adds the key "swap" to numbers.json.
For each sentence: the top six next tokens, the odds for ' coffee' and ' tea', and 'drinks' = the summed odds of a fixed
list of drink words (each one token; the list is saved with the result)."""
import json, os, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(1)
NAME = "Qwen/Qwen3.5-0.8B"
tok = AutoTokenizer.from_pretrained(NAME)
m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).eval()
DRINKS = [w for w in (" coffee", " tea", " water", " milk", " wine", " juice", " beer", " cocoa", " lemonade", " cider", " soda",
                      " whiskey", " champagne", " espresso", " chocolate") if len(tok(w).input_ids) == 1]
ids_d = [tok(w).input_ids[0] for w in DRINKS]
SENT = {"base": "She poured herself a cup of",
        "cup_to_bowl": "She poured herself a bowl of", "cup_to_glass": "She poured herself a glass of", "cup_to_pair": "She poured herself a pair of",
        "poured_to_bought": "She bought herself a cup of", "poured_to_found": "She found herself a cup of",
        "both": "She bought herself a pair of"}
out = {}
for k, s in SENT.items():
    with torch.no_grad():
        p = torch.softmax(m(tok(s, return_tensors="pt").input_ids).logits[0, -1].double(), -1)
    v, i = p.topk(6)
    out[k] = {"prompt": s, "top": [[tok.decode([int(a)]), round(float(b), 4)] for a, b in zip(i, v)],
              "coffee": round(float(p[tok(" coffee").input_ids[0]]), 4), "tea": round(float(p[tok(" tea").input_ids[0]]), 4),
              "drinks": round(float(p[ids_d].sum()), 4)}
    print(k, out[k], flush=True)
N = json.load(open("numbers.json"))
assert abs(out["base"]["coffee"] - N["cup"]["top"][0][1]) < 0.002, (out["base"], N["cup"]["top"][:2])      # same run as the video's numbers
N["swap"] = {"model": NAME, "script": "compute_swap.py", "drink_words": DRINKS, "sentences": out}
json.dump(N, open("numbers.json.tmp", "w"), indent=1)
os.replace("numbers.json.tmp", "numbers.json")
print("DONE")
