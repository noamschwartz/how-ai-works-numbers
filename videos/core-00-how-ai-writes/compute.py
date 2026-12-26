"""Real numbers for 'How AI writes' from a small open language model released in 2026 (Qwen3.5-0.8B, Apache 2.0).
Run: HF_HUB_OFFLINE=1 python compute.py   -> numbers.json.
Every number in the script and on screen comes from here. The model is used as a plain next-token predictor (no chat template)."""
import json, torch, numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
torch.set_num_threads(2); torch.manual_seed(0)
NAME = "Qwen/Qwen3.5-0.8B"
tok = AutoTokenizer.from_pretrained(NAME)
m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).eval()
tc = getattr(m.config, "text_config", m.config)
N = {"model": NAME, "params": sum(p.numel() for p in m.parameters()), "vocab": len(tok), "layers": tc.num_hidden_layers, "width": tc.hidden_size,
     "heads": tc.num_attention_heads, "layer_types": {t: list(tc.layer_types).count(t) for t in sorted(set(tc.layer_types))}}

def logits(prompt):
    ids = tok(prompt, return_tensors="pt").input_ids
    with torch.no_grad():
        return m(ids).logits[0, -1].double()

def top(prompt, k=10, temp=1.0):
    p = torch.softmax(logits(prompt) / temp, -1); v, i = p.topk(k)
    return [[tok.decode([int(a)]), round(float(b), 4)] for a, b in zip(i, v)]

def split(text):
    return [[tok.decode([t]), int(t)] for t in tok(text).input_ids]

CUP = "She poured herself a cup of"
N["cup"] = {"prompt": CUP, "tokens": split(CUP), "top": top(CUP, 12)}
p = torch.softmax(logits(CUP), -1); order = p.argsort(descending=True)
rank = {int(t): r + 1 for r, t in enumerate(order.tolist())}
N["cup"]["odd"] = {}
for w in [" lava", " cement", " gasoline", " sand", " soup", " milk", " water", " concrete", " mud", " the"]:
    ids = tok(w).input_ids
    if len(ids) == 1:
        N["cup"]["odd"][w] = {"p": float(p[ids[0]]), "rank": rank[ids[0]]}
N["cup"]["top3_sum"] = round(float(p[order[:3]].sum()), 4)
N["cup"]["temps"] = {str(t): top(CUP, 6, t) for t in (0.5, 0.7, 1.0, 1.5, 2.0)}
N["splits"] = {w: split(w) for w in ["She poured herself a cup of tea", " unbelievably", " tokenization", " strawberry", " cup", " poured",
                                     "Unbelievably, she poured herself a cup of tea.", " indistinguishable", " photosynthesis", " uncharacteristically"]}
FR = "The capital of France is"
N["france"] = {"prompt": FR, "top": top(FR, 8), "after_the": top(FR + " the", 6), "after_paris": top(FR + " Paris", 4)}

def gen(prompt, n, temp=None, seed=0):
    ids = tok(prompt, return_tensors="pt").input_ids
    g = torch.Generator().manual_seed(seed); steps = []
    for _ in range(n):
        with torch.no_grad():
            lg = m(ids).logits[0, -1].double()
        if temp is None:
            nxt = int(lg.argmax()); pr = float(torch.softmax(lg, -1)[nxt])
        else:
            pp = torch.softmax(lg / temp, -1); nxt = int(torch.multinomial(pp, 1, generator=g)); pr = float(pp[nxt])
        steps.append([tok.decode([nxt]), round(pr, 4)])
        ids = torch.cat([ids, torch.tensor([[nxt]])], 1)
    return {"text": tok.decode(ids[0]), "steps": steps}

def save():
    json.dump(N, open("numbers.json", "w"), indent=1)

N["greedy"] = gen(CUP, 120); print("GREEDY:", N["greedy"]["text"], flush=True); save()
N["greedy_tea"] = gen(CUP + " tea", 120); print("GREEDY TEA:", N["greedy_tea"]["text"], flush=True); save()
N["greedy_story"] = gen("Once upon a time, there was a", 120); print("STORY:", N["greedy_story"]["text"], flush=True); save()
N["sampled"] = {f"t{t}_s{s}": gen(CUP, 22, t, s) for t in (0.8, 1.5, 2.0) for s in (1, 2, 3, 4, 5, 6)}
for k, v in N["sampled"].items(): print(k, "|", v["text"], flush=True)
save()
# where a few tokens sit in the model's input embedding space
E = m.get_input_embeddings().weight.detach(); En = torch.nn.functional.normalize(E, dim=-1)
def nn(word, k=8):
    t = tok(word).input_ids
    if len(t) != 1: return None
    s = En @ En[t[0]]; v, i = s.topk(k + 1)
    return [[tok.decode([int(a)]), round(float(b), 3)] for a, b in zip(i[1:], v[1:])]
N["neighbours"] = {w: nn(w) for w in [" cup", " tea", " coffee", " poured"]}
words = [" tea", " coffee", " milk", " juice", " water", " cup", " mug", " glass", " bottle", " dog", " cat", " horse", " Paris", " London", " Rome", " ran", " walked", " jumped"]
words = [w for w in words if len(tok(w).input_ids) == 1]
X = torch.stack([En[tok(w).input_ids[0]] for w in words]).numpy(); X = X - X.mean(0)
U, S, Vt = np.linalg.svd(X, full_matrices=False); P = X @ Vt[:2].T
N["map"] = {"words": words, "xy": [[round(float(a), 4), round(float(b), 4)] for a, b in P], "explained": [round(float(s ** 2 / (S ** 2).sum()), 3) for s in S[:2]]}
save(); print(N["neighbours"]); print(N["map"]["words"])
# the same architecture with random weights: the guesses before training
tea = tok(" tea").input_ids[0]; ids = tok(CUP, return_tensors="pt").input_ids
del m, E, En
rnd = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(NAME)).eval()
with torch.no_grad():
    p = torch.softmax(rnd(ids).logits[0, -1].double(), -1)
v, i = p.topk(6)
N["untrained"] = {"top": [[tok.decode([int(a)]), float(b)] for a, b in zip(i, v)], "tea_p": float(p[tea]), "tea_rank": int((p > p[tea]).sum()) + 1, "uniform": 1 / len(tok)}
save()
print(json.dumps({k: N[k] for k in ("params", "vocab", "layers", "width", "heads", "layer_types")}))
print("CUP", N["cup"]["tokens"]); print(N["cup"]["top"]); print(N["cup"]["odd"]); print("top3", N["cup"]["top3_sum"])
for t, v in N["cup"]["temps"].items(): print("T", t, v)
for k, v in N["splits"].items(): print(repr(k), v)
print("FR", N["france"]); print("untrained", N["untrained"]); print("DONE")
