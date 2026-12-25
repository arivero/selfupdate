"""Are the blocks independent trainings? In every round all 30 blocks of SmolLM2 are solved apart from each other (they could run on 30 machines), each on the inputs recorded at the end of the last round; the first round uses the teacher's states.
usage: rounds.py N ROUNDS [keep]     keep: a block's equation holds the inputs of all rounds so far, not only the last"""
from capacity import *
N, K = int(sys.argv[1]), int(sys.argv[2]); keep = len(sys.argv) > 3; P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]][:N]; m = load(); st = Stack(m); I = [shown(p["key"], "Text", p["text"]) for p in P]; task = Task(st, I); lam = 1e-5; cat = lambda X: torch.cat([x[i] for x, i in zip(X, task.index)])
def equation(L, S):                            # rows of block L on inputs S: keys, outputs without change, weights
    k, o = zip(*[st.keyed(L, h) for h in S]); return cat(k), cat(o)
inp = [[task.start]] + [[task.spread(task.want[L-1])] for L in range(1, 30)]; G = [torch.zeros(1536, 1536, dtype=torch.double) for _ in range(30)]; X = [torch.zeros(1536, 576, dtype=torch.double) for _ in range(30)]
def forward(mem): S = task.start; out = []; [out.append(S := [o + a @ mem[L] for a, o in (st.keyed(L, h) for h in S)]) for L in range(30)]; return out
for r in range(K):
    mem = []
    for L in range(30):
        k, o = equation(L, inp[L][-1]); w = (1/size(task.want[L])).sqrt()[:, None]; q, c = (k*w).double(), ((task.want[L]-o)*w).double(); g, x = q.T @ q, q.T @ c
        if keep: G[L] += g; X[L] += x; g, x = G[L].clone(), X[L]
        g.diagonal().add_(lam*g.diagonal().mean()); mem.append(torch.cholesky_solve(x, torch.linalg.cholesky(g)).float())
    out = forward(mem); left = [(((cat(h)-task.want[L]).square().mean(-1))/size(task.want[L])).mean().item() for L, h in enumerate(out)]; st.put(mem); e = right_tokens(m, I); st.put(); inp = [[task.start]] + [[h] for h in out[:-1]]
    row = dict(passages=N, keep=keep, round=r+1, exact=e[0], tokens_right=round(e[1], 4), left=[round(left[i], 5) for i in (0, 4, 9, 14, 19, 24, 29)]); print("ROUND", row, flush=True); open(HERE + "rounds.jsonl", "a").write(json.dumps(row) + "\n")
