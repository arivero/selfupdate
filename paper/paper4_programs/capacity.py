"""How much does one memory hold? usage: capacity.py N[,N...] CONFIG[,CONFIG...] [once|shown]   CONFIG = r256 | m768 (unknowns, full rank) | r256u0.01 (protection) | s0, s1 (an equation in every second block only) | t576 (blocks read the teacher's states, v4.6's rule)"""
from teach import *
def right_tokens(m, items, budget=3000):       # with the memory on: every token of the text the first choice = greedy recitation word for word
    ex = n = ok = 0; per = []
    for b in batches([len(v) for _, v, _ in items], budget):
        h = m.model(input_ids=pad([[items[i][0][j] for j in items[i][1]] for i in b])).last_hidden_state
        for r, i in enumerate(b): t, v, s = items[i]; k = len(v)-s; e = m.lm_head(h[r, s-1:len(v)-1]).argmax(-1) == torch.tensor(t[-k:]); ex += bool(e.all()); ok += int(e.sum()); n += k; per.append((i, int(k if e.all() else (~e).nonzero()[0])/k))
    return ex, ok/n, sum(x for _, x in per)/len(per)
if __name__ == "__main__":
    P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]]; kind = sys.argv[3] if len(sys.argv) > 3 else "shown"; f = shown if kind == "shown" else once
    m = load(); st = Stack(m); win = windows() if "u" in sys.argv[2] else None
    for N in map(int, sys.argv[1].split(",")):
        t = time.time(); I = [f(p["key"], "Text", p["text"]) for p in P[:N]]; task = Task(st, I, win); common = len(enc(A)) + 8; text = sum(len(v)-s for _, v, s in I); print(f"N {N}: {task.T} tokens seen, {text} of text, teacher states in {time.time()-t:.0f}s", flush=True)
        for c in sys.argv[2].split(","):
            t = time.time(); g = re.match(r"([rmst])(\d+)(?:u([\d.]+))?(?:l([\de.-]+))?$", c); kw = {"r": dict(rank=int(g[2])), "m": dict(unknowns=int(g[2])), "s": dict(active=set(range(int(g[2]), 30, 2))), "t": dict(inputs="teacher", rank=int(g[2]))}[g[1]]
            mem = task.solve(**kw, mu=float(g[3] or 0), lam=float(g[4] or 1e-5)); st.put(mem); ex, tk, pre = right_tokens(m, I); st.put()
            row = dict(model="SmolLM2-135M", teacher=kind, passages=N, tokens_seen=task.T, tokens_text=text, config=c, exact=ex, tokens_right=round(tk, 4), before_first_error=round(pre, 4), left_first=round(task.left[0], 5), left_mid=round(task.left[14], 5), left_last=round(task.left[-1], 5), seconds=round(time.time()-t))
            print("  ", {k: v for k, v in row.items() if k not in ("model", "teacher", "passages", "tokens_seen", "tokens_text")}, flush=True); open(HERE + "capacity.jsonl", "a").write(json.dumps(row) + "\n")
