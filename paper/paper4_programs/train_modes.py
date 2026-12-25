"""Can the blocks be trained apart from each other? Same small models, facts, adapters, step sizes and number of steps per block as train_small.py; only what a block reads, and when, differs.
usage: train_modes.py BLOCKS FACTS MODE STEPS [SEED]     MODE = seq (one block after the other, each on the finished blocks below it) | rounds:R (all blocks apart, on recorded inputs; the inputs are recorded again R-1 times; first the teacher's) | noise:S (all apart, teacher's states plus noise of relative size S)"""
import sys; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from places import common, small, WORK; C = common(); import os, random, time, json, math, torch
torch.set_num_threads(int(os.environ.get("T", 1)))
n, N, mode, steps = int(ARG[0]), int(ARG[1]), ARG[2], int(ARG[3]); seed = int(ARG[4]) if len(ARG) > 4 else 1; lr, R, MB = 1e-3, 32, 96
m = small(n); m.requires_grad_(False)
r = random.Random(seed); known = C.random_facts(256, random.Random(0)); Fa = C.random_facts(3*N+16, r, avoid=[k for k, _ in known]); full = []
for f in Fa: ps = r.sample([g for g in Fa if g is not f], C.M-1) + [f]; r.shuffle(ps); a, p, q, x = C.segments(f, ps); full.append(a + p + q + x)
full = torch.tensor(full); lg = m(input_ids=full).logits.argmax(-1); ok = (lg[:, C.A0-1:-1] == full[:, C.A0:]).all(1); full = full[ok][:N]; vis = list(range(C.P0)) + list(range(C.P1, C.T)); ids = full[:, vis]; s0 = C.P0 + C.MID; layers = m.model.layers
rope = lambda k: m.model.rotary_emb(torch.zeros(1), torch.arange(k)[None])
def step(L, h): o = layers[L](h, attention_mask=None, position_ids=torch.arange(h.shape[1])[None], position_embeddings=rope(h.shape[1])); return o[0] if isinstance(o, tuple) else o
with torch.no_grad():
    h = m.model.embed_tokens(full); tch = [h[:, vis]]
    for L in range(n): h = step(L, h); tch.append(h[:, vis])
torch.manual_seed(seed); params = [[] for _ in range(n)]
class Lora(torch.nn.Module):
    def __init__(s, lin, own): super().__init__(); s.lin = lin; s.A = torch.nn.Parameter(torch.randn(lin.in_features, R)/math.sqrt(R)/math.sqrt(3)); s.B = torch.nn.Parameter(torch.zeros(R, lin.out_features)); own.extend([s.A, s.B])
    def forward(s, x): return s.lin(x) + 2.0*(x @ s.A) @ s.B
for L, l in enumerate(layers):
    for mod, name in [(l.self_attn, k) for k in ("q_proj", "k_proj", "v_proj", "o_proj")] + [(l.mlp, k) for k in ("gate_proj", "up_proj", "down_proj")]: setattr(mod, name, Lora(getattr(mod, name), params[L]))
sz = [t.square().mean(-1).clamp_min(1e-12) for t in tch]; x0 = m.model.embed_tokens(ids); opt = [torch.optim.Adam(p, lr=lr) for p in params]; done = [0]*n; order = [[] for _ in range(n)]; gen = [torch.Generator().manual_seed(seed) for _ in range(n)]; ng = torch.Generator().manual_seed(7)
def fit(L, x, k, noise=0.0):                   # k steps of block L alone, on fixed inputs x
    for _ in range(k):
        if len(order[L]) < min(MB, N): order[L] = torch.randperm(len(ids), generator=gen[L]).tolist()
        b = torch.tensor(order[L][:MB]); order[L] = order[L][MB:]; y = x[b]
        if noise: y = y + noise*y.square().mean(-1, keepdim=True).sqrt()*torch.randn(y.shape, generator=ng)
        for g in opt[L].param_groups: g["lr"] = lr*min(1, (done[L]+1)/50)*(1 - 0.95*done[L]/steps)
        opt[L].zero_grad(set_to_none=True); loss = ((step(L, y) - tch[L+1][b]).square().mean(-1)/sz[L+1][b]).mean(); loss.backward(); opt[L].step(); done[L] += 1
def recall():
    with torch.no_grad(): g = m(input_ids=ids).logits.argmax(-1)[:, s0-1:-1] == ids[:, s0:]; return int(g.all(1).sum()), round(g.float().mean().item(), 4)
t0 = time.time(); hist = []
if mode == "seq":
    x = x0
    for L in range(n):
        fit(L, x, steps)
        with torch.no_grad(): x = step(L, x)
elif mode.startswith("rounds"):
    K = int(mode.split(":")[1]); inp = tch[:n]
    for k in range(K):
        for L in range(n): fit(L, inp[L], steps//K)
        with torch.no_grad():
            x = x0; inp = []
            for L in range(n): inp.append(x); x = step(L, x)
        hist.append(recall()[0])
else:
    for L in range(n): fit(L, tch[L], steps, float(mode.split(":")[1]))
a = recall(); row = dict(layers=n, facts=len(ids), rule=mode, updates=steps, seed=seed, exact=a[0], tokens_right=a[1], after_each_round=hist, seconds=round(time.time()-t0)); open(WORK + "train_modes.jsonl", "a").write(json.dumps(row) + "\n"); print("MODE", row, flush=True)
