"""The equation on two small models of equal width (256 MLP units), trained alike, 4 and 8 blocks deep; three draws of facts each. Writes depth_small.jsonl"""
import sys, json; from places import common, small, WORK; C = common(); import random, torch; import mem as M
torch.set_grad_enabled(False)
def run(n, N, seed=1, **kw):
    m = small(n); M.END = C.EOS; st = M.Stack(m); r = random.Random(seed); known = C.random_facts(256, random.Random(0)); F = C.random_facts(3*N+16, r, avoid=[k for k, _ in known]); items = []
    for f in F:                                # keep the facts that the model reads right from a passage of four
        ps = r.sample([g for g in F if g is not f], C.M-1) + [f]; r.shuffle(ps); a, p, q, x = C.segments(f, ps); full = a + p + q + x; items.append((full, list(range(len(a))) + list(range(len(a)+len(p), len(full))), len(a)+len(q)))
    lg = m(input_ids=torch.tensor([t for t, _, _ in items])).logits.argmax(-1); ok = (lg[:, C.A0-1:-1] == torch.tensor([t for t, _, _ in items])[:, C.A0:]).all(1); share = ok.float().mean().item(); items = [i for i, o in zip(items, ok) if o][:N]
    task = M.Task(st, items); out = []
    for name, k in kw["configs"].items():
        st.put(task.solve(**k)); v = torch.tensor([[t[j] for j in v] for t, v, _ in items]); s = items[0][2]; g = m(input_ids=v).logits.argmax(-1)[:, s-1:-1] == v[:, s:]; st.put(); out.append((name, int(g.all(1).sum()), round(g.float().mean().item(), 4)))
    return share, len(items), out
out = open(WORK + "depth_small.jsonl", "w")
for N in map(int, (sys.argv[1] if len(sys.argv) > 1 else "16,24,32,48,64,96,128,192,256").split(",")):
    tot = {}
    for seed in (1, 2, 3):
        for n in (4, 8):
            conf = {"own": {}, "teacher": dict(inputs="teacher"), "half width": dict(unknowns=128)}
            if n == 8: conf |= {"every second block, 1 3 5 7": dict(active={1, 3, 5, 7}), "every second block, 0 2 4 6": dict(active={0, 2, 4, 6})}
            for name, ex, tk in run(n, N, seed, configs=conf)[2]: tot.setdefault((n, name), []).append((ex, tk))
    for (n, name), v in tot.items(): out.write(json.dumps(dict(blocks=n, rule=name, facts=N, exact=[a for a, _ in v], share=round(sum(a for a, _ in v)/len(v)/N, 4), tokens_right=round(sum(b for _, b in v)/len(v), 4))) + "\n")
    out.flush(); print(N, {f"{n} {name}": round(sum(a for a, _ in v)/len(v)/N, 3) for (n, name), v in tot.items()}, flush=True)
