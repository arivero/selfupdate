"""mem.py's solver on paper 3's 16 passages: does it give what the paper's own script gave (13 of 16 at rank 256, protection 0.01)?"""
from capacity import *
R = json.load(open(sys.argv[1])); m = load(); st = Stack(m); win = windows()
O = [item(r["question"], r["context"]) for r in R]; H = [shown(r["question"], "Text", r["context"]) for r in R]
for name, I in (("once (paper)", O), ("shown 3 times", H)):
    ok, bad = teacher_right(m, I); print(name, "| teacher right on every token of the true text:", sum(ok), "of 16")
    task = Task(st, I, win); print("tokens seen", task.T, "text", sum(len(v)-s for _, v, s in I), flush=True)
    for c in ("r256u0.01", "r256", "r576", "r64", "r128u0.01"):
        g = re.match(r"r(\d+)(?:u([\d.]+))?$", c); mem = task.solve(rank=int(g[1]), mu=float(g[2] or 0)); st.put(mem); ex, tk, pre = right_tokens(m, I); st.put(); print(f"  {c:10s} exact {ex}/16  tokens {tk:.4f}  before first error {pre:.3f}  left {task.left[0]:.5f} {task.left[14]:.5f} {task.left[-1]:.5f}", flush=True)
