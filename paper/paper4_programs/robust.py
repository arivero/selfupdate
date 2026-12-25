"""Does a memory solved in 32-bit arithmetic still recite when the model runs in 16-bit (bfloat16)? By ridge and by protection. usage: robust.py quijote|squad"""
import sys; from places import P3; sys.path.insert(0, str(P3 / "smollm2")); WHAT = sys.argv[1]; GRID = sys.argv[2] if len(sys.argv) > 2 else "0:1e-5,0:1e-4,0:1e-3,0:1e-2,0.01:1e-5,0.01:1e-4"
sys.argv = ["x", "x", "IX"]; from capacity import *; import fast16
from quijote import taught
if WHAT == "quijote": X = taught("IX")[:23]; I = [shown(q, "Texto", x, k) for q, x, k, _ in X]
else: I = [shown(p["key"], "Text", p["text"]) for p in [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]][:32]]
m = load(); st = Stack(m); win = windows(); task = Task(st, I, win); b = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).eval(); on = [None]*30
for L, l in enumerate(b.model.layers): l.mlp.down_proj.register_forward_hook(lambda _m, a, o, L=L: o if on[L] is None else o + ((a[0].float() @ on[L][0]) @ on[L][1]).to(o.dtype))
def low(D, r=256): V = torch.linalg.eigh((D.T @ D).double())[1][:, -r:].float(); return D @ V, V.T.contiguous()
for c in GRID.split(","):
    mu, lam = map(float, c.split(":")); mem = [low(D) for D in task.solve(rank=256, mu=mu, lam=lam)]; st.put(mem); a32 = right_tokens(m, I); st.put(); on[:] = mem; a16 = right_tokens(b, I); on[:] = [None]*30
    print("ROBUST", dict(items=WHAT, n=len(I), mu=mu, ridge=lam, exact_32bit=a32[0], tokens_32bit=round(a32[1], 4), exact_16bit=a16[0], tokens_16bit=round(a16[1], 4), size=round(sum(float((x @ y).square().sum()) for x, y in mem)**.5, 1)), flush=True)
