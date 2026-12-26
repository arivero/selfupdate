"""How much does the change of each single layer disturb the rest of the model? The untouched model gets the taught change of ONE layer at a time (and of all together), and reads texts that were not taught.
Divergence of its next words from those of the untouched model, in thousandths (mean over the tokens). harm.py MODEL_FOLDER TESTS.jsonl ADAPTERS ..."""
import json, sys, torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False); D = "cuda"; tok = AutoTokenizer.from_pretrained(sys.argv[1]); model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.float32).to(D).eval(); N = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
T = {}
for l in open(sys.argv[2], encoding="utf-8"):
    r = json.loads(l)
    if r["kind"] in ("prose", "Spanish"): T.setdefault(r["kind"], []).append(r)
key = next(k for k in ("text", "prompt", "passage") if k in T["prose"][0]); X = {k: [tok(r[key], return_tensors="pt", add_special_tokens=False).input_ids.to(D) for r in v] for k, v in T.items()}; base = {k: [model(x).logits.log_softmax(-1) for x in v] for k, v in X.items()}
def far(): return [1000 * sum(((b.exp() * (b - model(x).logits.log_softmax(-1))).sum(-1).mean().item()) for x, b in zip(X[k], base[k])) / len(X[k]) for k in ("prose", "Spanish")]
out = {}
for a in sys.argv[3:]:
    A = load_file(a + "/adapter_model.safetensors"); c = json.load(open(a + "/adapter_config.json")); s = c["lora_alpha"] / c["r"]; Ls = sorted({int(k.split("layers.")[1].split(".")[0]) for k in A})
    def put(L, sign):
        for n in N: k = f"base_model.model.model.layers.{L}.{n}"; W = model.model.layers[L].get_submodule(n).weight; W += sign * s * A[k + ".lora_B.weight"].to(D).float() @ A[k + ".lora_A.weight"].to(D).float()
    R = {}
    for L in Ls: put(L, 1); R[L + 1] = far(); put(L, -1)
    for L in Ls: put(L, 1)
    whole = far()
    for L in Ls: put(L, -1)
    out[a] = dict(single=R, whole=whole, back=far()); print(f"{a.split('/')[-1]}: all layers together: English {whole[0]:.0f}, Spanish {whole[1]:.0f}; sum of the single ones {sum(v[0] for v in R.values()):.0f}, {sum(v[1] for v in R.values()):.0f}"); print("   one layer at a time, English: " + " ".join(f"{L}:{v[0]:.1f}" for L, v in R.items())); print("   one layer at a time, Spanish: " + " ".join(f"{L}:{v[1]:.1f}" for L, v in R.items()), flush=True)
json.dump(out, open("look/harm.json", "w"))
