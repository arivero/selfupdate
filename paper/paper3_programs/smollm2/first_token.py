"""Size of each token's state, block by block, for the prompts of set A; and what the first token does to a pooled loss."""
from common import *
torch.set_num_threads(1); S = json.load(open(f"{ROOT}/sets/A.set.json"))["taught"]; m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval(); N = 31; first, med, mx, pooled, per, wo = ([[] for _ in range(N)] for _ in range(6))
with torch.no_grad():
    for r in S:
        a, p, c = (enc(x) for x in segments(r["question"], r["context"], "system")); ans = r["system"]["ids"]; ids = a + p + c + ans; keep = list(range(len(a))) + list(range(len(a)+len(p), len(ids)))
        T = m(torch.tensor([ids]), output_hidden_states=True).hidden_states; U = m(torch.tensor([[ids[i] for i in keep]]), output_hidden_states=True).hidden_states
        for L in range(N):
            t, s = T[L][0, keep], U[L][0]; z = t.pow(2).mean(-1); d = (t-s).pow(2).mean(-1); first[L].append(z[0].item()); med[L].append(z[1:].median().item()); mx[L].append(z[1:].max().item()); pooled[L].append((d.sum()/z.sum()).item()); per[L].append((d/z).mean().item()); wo[L].append((d[1:].sum()/z[1:].sum()).item())
A = lambda x: [sum(v)/len(v) for v in x]
o = dict(first=A(first), median=A(med), max_other=A(mx), pooled=A(pooled), per_token=A(per), pooled_without_first=A(wo)); json.dump(o, open(f"{ROOT}/first_token.json", "w"))
for L in (0, 1, 3, 6, 10, 11, 12, 13, 15, 20, 25, 28, 29, 30): print(L, f"first {o['first'][L]:.3g} median other {o['median'][L]:.3g} ratio {o['first'][L]/o['median'][L]:.0f} | distance pooled {o['pooled'][L]:.2e} without first token {o['pooled_without_first'][L]:.2e} per token {o['per_token'][L]:.2e}")
