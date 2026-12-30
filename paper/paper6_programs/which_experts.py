"""Where does a lesson go in a model with experts: to which layers, and there to which experts?
usage: which_experts.py RUN_FOLDER OUT.json        RUN_FOLDER: a lesson of sweep with adapters (adapter_model.safetensors, blocks.tsv)
Size of a change: the sum of the squares of all numbers in B A, from the small matrices A A' and B' B. "In effect" is how many experts would share something equally: (sum)^2 / sum of squares.
What an expert's change does to a text also depends on how often the text visits it: work = visits x squared change."""
import json, mmap, struct, sys
import numpy as np

run, out = sys.argv[1:3]; C = json.load(open(f"{run}/adapter_config.json")); f = open(f"{run}/adapter_model.safetensors", "rb"); n = struct.unpack("<Q", f.read(8))[0]; H = json.loads(f.read(n)); M = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
def tensor(k): h = H[k]; a, b = h["data_offsets"]; assert h["dtype"] == "F32"; return np.frombuffer(M, "<f4", (b - a) // 4, 8 + n + a).reshape(h["shape"]).astype(np.float64)
def scale(name, r):
    a = next((v for k, v in (C.get("alpha_pattern") or {}).items() if k.strip("^$").replace("\\", "") in name or __import__("re").search(k, name)), C["lora_alpha"]); return a / r
def size(name):
    A, B = tensor(name + ".lora_A.weight"), tensor(name + ".lora_B.weight"); return scale(name, A.shape[0]) ** 2 * float(((B.T @ B) * (A @ A.T)).sum())
def effect(v): v = np.asarray(v, float); return float(v.sum() ** 2 / (v ** 2).sum()) if v.sum() else 0.0
def rank(v): u, i, c = np.unique(v, return_inverse=True, return_counts=True); return (np.cumsum(c) - (c - 1) / 2)[i]
def corr(a, b): return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])
def top(v, k): v = np.sort(np.asarray(v, float))[::-1]; return float(v[:k].sum() / v.sum()) if v.sum() else 0.0

MLP = next(k.split(".")[5] for k in H if ".experts." in k)                 # mlp in Qwen3-MoE, block_sparse_moe in Granite
T = [l.split("\t") for l in open(f"{run}/blocks.tsv").read().splitlines()]; c = T[0].index; rows = []
for r in T[1:]:
    L = int(r[0]) - 1; text, plain = (np.array(r[c(k)].split(","), float) for k in ("visits_of_text", "visits_of_ordinary_text")); P = f"base_model.model.model.layers.{L}."
    att = {k: size(P + f"self_attn.{k}_proj") for k in "qkvo"}; exp = np.array([sum(size(P + f"{MLP}.experts.{e}.{k}_proj") for k in ("gate", "up", "down")) for e in range(len(text))])
    own = text / text.sum() / np.maximum(plain / plain.sum(), 1e-6); work, harm = text * exp, plain * exp
    rows.append(dict(layer=L + 1, attention=sum(att.values()), experts=float(exp.sum()), missing=float(r[1]), left=float(r[2]), change_in_effect=effect(exp), text_in_effect=effect(text), plain_in_effect=effect(plain), work_in_effect=effect(work), change_top8=top(exp, 8), text_top8=top(text, 8), work_top8=top(work, 8),
        never=int((text == 0).sum()), change_text=corr(exp, text), change_plain=corr(exp, plain), text_plain=corr(text, plain), change_own=corr(exp[text > 0], own[text > 0]), per_expert=[float(f"{x:.4g}") for x in exp], text=[int(x) for x in text], plain=[int(x) for x in plain]))
json.dump(dict(run=run.rstrip("/").split("/")[-1], experts=len(text), active=8, layers=rows), open(out, "w"))
print(f"layer  att.  experts | in effect of {len(rows[0]['text'])}: change text ordinary work | top 8: change text work | never visited | rank correlation of the change with: text, ordinary, text/ordinary")
for x in rows:
    if x["layer"] % 4 == 0 or x["layer"] in (1, 2): print(f"{x['layer']:4d} {x['attention']:7.2f} {x['experts']:7.2f} | {x['change_in_effect']:5.0f} {x['text_in_effect']:5.0f} {x['plain_in_effect']:5.0f} {x['work_in_effect']:5.0f} | {x['change_top8']:.0%} {x['text_top8']:.0%} {x['work_top8']:.0%} | {x['never']:3d} | {x['change_text']:+.2f} {x['change_plain']:+.2f} {x['change_own']:+.2f}")
q = lambda i, v: float(np.mean([np.array(v(x))[np.argsort(x["plain"], kind="stable")][i * len(x["plain"]) // 4:(i + 1) * len(x["plain"]) // 4].sum() / max(sum(v(x)), 1e-30) for x in rows]))
print("experts by the visits of ordinary text, quiet to busy | share of the change, of the text's visits, of visits x change")
for i in range(4): print(f"  quarter {i + 1}: {q(i, lambda x: x['per_expert']):.0%} {q(i, lambda x: x['text']):.0%} {q(i, lambda x: [a * b for a, b in zip(x['text'], x['per_expert'])]):.0%}")
a = lambda k, s=slice(None): float(np.mean([x[k] for x in rows][s]))
t = len(rows) // 3
for name, s in (("lower third", slice(0, t)), ("middle", slice(t, 2 * t)), ("upper", slice(2 * t, None)), ("all", slice(None))): print(name, {k: round(a(k, s), 2) for k in ("attention", "experts", "change_in_effect", "text_in_effect", "plain_in_effect", "work_in_effect", "change_top8", "work_top8", "never", "change_text", "change_plain", "text_plain", "change_own")})
