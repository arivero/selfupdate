"""Block-local training against the equation, on the two small models of equal width: how many facts, by input rule and depth?
usage: train_small.py LAYERS N RULE(own|teacher|e2e) UPDATES [SEED] [LR] [RANK]        updates on 96 facts each; LoRA on all seven matrices of every block; error of every visible token relative to its own size; no gradient passes between blocks (own, teacher)"""
import sys; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
from places import common, small, WORK; C = common(); import os, random, time, json, math, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("T", 1)))
n, N, rule, passes = int(ARG[0]), int(ARG[1]), ARG[2], int(ARG[3]); seed = int(ARG[4]) if len(ARG) > 4 else 1; lr = float(ARG[5]) if len(ARG) > 5 else 1e-3; R = int(ARG[6]) if len(ARG) > 6 else 32
m = small(n); m.requires_grad_(False)
r = random.Random(seed); known = C.random_facts(256, random.Random(0)); Fa = C.random_facts(3*N+16, r, avoid=[k for k, _ in known]); full = []
for f in Fa: ps = r.sample([g for g in Fa if g is not f], C.M-1) + [f]; r.shuffle(ps); a, p, q, x = C.segments(f, ps); full.append(a + p + q + x)
full = torch.tensor(full); lg = m(input_ids=full).logits.argmax(-1); ok = (lg[:, C.A0-1:-1] == full[:, C.A0:]).all(1); full = full[ok][:N]; vis = list(range(C.P0)) + list(range(C.P1, C.T)); ids = full[:, vis]; s0 = C.P0 + C.MID; layers = m.model.layers
rope = lambda k: m.model.rotary_emb(torch.zeros(1), torch.arange(k)[None])
def step(L, h): o = layers[L](h, attention_mask=None, position_ids=torch.arange(h.shape[1])[None], position_embeddings=rope(h.shape[1])); return o[0] if isinstance(o, tuple) else o
with torch.no_grad():
    h = m.model.embed_tokens(full); tch = [h[:, vis]]
    for L in range(n): h = step(L, h); tch.append(h[:, vis])
    tlog = m.lm_head(m.model.norm(tch[-1][:, s0-1:-1])).log_softmax(-1)
torch.manual_seed(seed); params = []
class Lora(torch.nn.Module):
    def __init__(s, lin): super().__init__(); s.lin = lin; s.A = torch.nn.Parameter(torch.randn(lin.in_features, R)/math.sqrt(R)*1.0/ math.sqrt(3)); s.B = torch.nn.Parameter(torch.zeros(R, lin.out_features)); params.extend([s.A, s.B])
    def forward(s, x): return s.lin(x) + 2.0*(x @ s.A) @ s.B
for l in layers:
    for mod, name in [(l.self_attn, k) for k in ("q_proj", "k_proj", "v_proj", "o_proj")] + [(l.mlp, k) for k in ("gate_proj", "up_proj", "down_proj")]: setattr(mod, name, Lora(getattr(mod, name)))
opt = torch.optim.Adam(params, lr=lr); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/50) * (1 - 0.95*s/passes)); x0 = m.model.embed_tokens(ids); sz = [t.square().mean(-1).clamp_min(1e-12) for t in tch]
def recall():
    with torch.no_grad(): g = m(input_ids=ids).logits.argmax(-1)[:, s0-1:-1] == ids[:, s0:]; return int(g.all(1).sum()), round(g.float().mean().item(), 4)
hist = []; t0 = time.time(); order = []; MB = 96; g0 = torch.Generator().manual_seed(seed)
for e in range(passes):
    if len(order) < min(MB, len(ids)): order = torch.randperm(len(ids), generator=g0).tolist()
    b = torch.tensor(order[:MB]); order = order[MB:]; y = [t[b] for t in tch]; z = [v[b] for v in sz]
    if e % max(1, passes//8) == 0: hist.append((e, *recall()))
    opt.zero_grad(set_to_none=True); x = x0[b]; loss = 0.0; per = []
    for L in range(n):
        if rule == "teacher": x = y[L]
        h = step(L, x if rule == "e2e" else x.detach())
        if rule != "e2e": l = ((h - y[L+1]).square().mean(-1)/z[L+1]).mean(); loss = loss + l; per.append(l.item())
        x = h
    if rule == "e2e": loss = F.kl_div(m.lm_head(m.model.norm(x[:, s0-1:-1])).log_softmax(-1), tlog[b], log_target=True, reduction="batchmean")/tlog.shape[1]
    loss.backward(); opt.step(); sched.step()
a = recall(); row = dict(layers=n, facts=len(ids), rule=rule, updates=passes, seed=seed, lr=lr, rank=R, exact=a[0], tokens_right=a[1], history=hist, loss_last=[round(v, 6) for v in per], seconds=round(time.time()-t0)); open(WORK + "train_small.jsonl", "a").write(json.dumps(row) + "\n")
print(f"{n} blocks, {len(ids)} facts, {rule:7s} {passes} updates lr {lr}: recited {a[0]} ({a[0]/len(ids):.3f}), tokens {a[1]} | {hist} | {row['seconds']}s", flush=True)
