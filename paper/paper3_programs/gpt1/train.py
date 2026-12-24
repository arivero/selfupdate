"""Teach GPT-1 invented lines with one of several training rules; the same LoRA matrices everywhere (q, o, both MLP; never K or V).
old    v4.6 as run so far: teacher states in, teacher states out, loss on the answer tokens only
new    the pull request: same law, loss on every token the student sees
own    v5's rule: the student's own detached state in, teacher states out on the rows that predict the answer; prompt rows held at the base states
ownall own detached state in, teacher states out on every visible token
mix    half the steps teacher states, half own states (every visible token)
e2e    ordinary distillation: KL on the output, gradient through all blocks"""
import argparse, json, time, sys; from gpt1 import *
from data import SP, QL, TM
ap = argparse.ArgumentParser()
for k, v in dict(rule="new", n=48, r=64, seed=0, lr=1e-3, steps=300, mb=16, anchor=0.0, every=25, out="runs.jsonl", tag="", save="", wd=0.0, scale=2.0, warm=20, const=0).items(): ap.add_argument("--"+k, type=type(v), default=v)
a = ap.parse_args(); torch.set_num_threads(int(__import__("os").environ.get("THREADS", 1)))
d = torch.load(f"data_{a.seed}.pt"); m = GPT1(a.scale); ON = list(range(NL)); m.lora = lora_init(a.r, a.seed, ON)
params = [p for v in m.lora.values() for p in v]; n = a.n
ids, ln_, H_ = d["ids"][:n], d["len"][:n], d["h"][:, :n]; preH = d["pre_h"]; assert len(ids) == n, len(ids)
rowidx = torch.arange(TM)[None]; vis = rowidx < ln_[:, None]; ans = (rowidx >= QL) & vis; pred = (rowidx >= QL-1) & (rowidx < ln_[:, None]-1)
pos = torch.arange(SP, SP+TM)[None]
causal = torch.ones(TM, TM, dtype=torch.bool).tril(); JM = torch.cat([torch.ones(TM, SP, dtype=torch.bool), causal], 1)
def step_block(i, x, pre, on=True):
    """x: [B,T,D] question+answer rows, pre: [1,S,D] shared preamble rows. Returns both outputs."""
    kv = torch.cat([pre.expand(x.shape[0], -1, -1), x], 1)
    return m.block(i, x, JM, on, kvx=kv), m.block(i, pre, None, on)
def walk(idx, on=True, detach=False):
    x, pre = m.embed(ids[idx], pos), preH[0][None]; X, P = [x], [pre]
    for i in range(NL):
        if detach: x, pre = x.detach(), pre.detach()
        x, pre = step_block(i, x, pre, on); X.append(x); P.append(pre)
    return X, P
def nm(y, t, w): return ((y - t).pow(2).mean(-1) * w).sum() / (t.pow(2).mean(-1) * w).sum()
with torch.no_grad():
    cX, _ = walk(torch.arange(n), on=False); cX = torch.stack(cX)                # what the untouched model computes without the passage
    AH = torch.stack([h.half() for h in m.states(d["anchor"], on=False)]) if a.anchor else None
    HO = d["heldout"]; hoH = m.states(HO, on=False)[-1]
Hn = [H_[i] for i in range(NL+1)]
def local(idx, rule, only=None):
    """list of per-block losses; each one reaches the adapters of its own block only"""
    L = []; w = {"old": ans, "new": vis, "own": pred, "ownall": vis}[rule][idx].float(); teach = rule in ("old", "new")
    x, pre = m.embed(ids[idx], pos), preH[0][None]; q = ((rowidx < QL-1).expand(len(idx), -1)).float()
    for i in range(NL):
        if only is not None and i not in only: continue
        if teach: x, pre = Hn[i][idx], preH[i][None]
        y, yp = step_block(i, x.detach(), pre.detach()); l = nm(y, Hn[i+1][idx], w)
        if rule != "old":                                                        # preamble rows count once per item, as in the patch
            t, tp = Hn[i+1][idx], preH[i+1][None]; num = ((y-t).pow(2).mean(-1)*w).sum() + (yp-tp).pow(2).mean(-1).sum()*len(idx); den = (t.pow(2).mean(-1)*w).sum() + tp.pow(2).mean(-1).sum()*len(idx)
            l = num/den * (den/(t.pow(2).mean(-1)*w).sum())                      # same scale as the item rows alone
        if rule == "own": l = l + nm(y, cX[i+1][idx], q)
        L.append(l); x, pre = y, yp
    return L
def anchor_loss(k, rule):
    ix = torch.randint(0, 256, (8,), generator=gen)
    if rule == "e2e":
        h = m.states(d["anchor"][ix])[-1]; return F.kl_div(m.logits(h[:, ::3]).log_softmax(-1), m.logits(AH[-1][ix][:, ::3].float()).log_softmax(-1), log_target=True, reduction="batchmean") / 16
    x = AH[0][ix].float(); s = 0.0
    for i in range(NL):
        if rule in ("old", "new"): x = AH[i][ix].float()
        y = m.block(i, x.detach()); s = s + nm(y, AH[i+1][ix].float(), torch.ones(8, 48)); x = y
    return s
@torch.no_grad()
def recite():
    """greedy recitation without the passage, with cached keys and values"""
    pre = preH[0][None]; KV = []
    def kvof(i, x): B, S, _ = x.shape; return m.lin(x, *m.kvw[i], None, False).view(B, S, 2, H, -1).permute(2, 0, 3, 1, 4)
    def fwd(x, mask):
        for i in range(NL):
            k = kvof(i, x); KV[i] = k if KV[i] is None else torch.cat([KV[i], k], 3); p = m.W["h"][i]; B, T, _ = x.shape
            q = m.lin(x, *m.qw[i], (i, "q"), True).view(B, T, H, -1).transpose(1, 2)
            z = F.scaled_dot_product_attention(q, KV[i][0], KV[i][1], attn_mask=mask).transpose(1, 2).reshape(B, T, D)
            u = ln(x + m.lin(z, p[2], p[3], (i, "o"), True), p[4], p[5]); v = m.lin(F.gelu(m.lin(u, p[6], p[7], (i, "fc"), True), approximate="tanh"), p[8], p[9], (i, "pj"), True); x = ln(u + v, p[10], p[11])
        return x
    KV = [None]*NL; fwd(pre, torch.ones(SP, SP, dtype=torch.bool).tril()); KV = [k.expand(-1, n, -1, -1, -1) for k in KV]
    x = fwd(m.embed(ids[:, :QL], pos[:, :QL]), JM[:QL, :SP+QL]); out = []
    for t in range(TM-QL):
        nx = m.logits(x[:, -1]).argmax(-1); out.append(nx)
        if t < TM-QL-1: x = fwd(m.embed(nx[:, None], pos[:, QL+t:QL+t+1]), None)
    g = torch.stack(out, 1); ok = ((g == ids[:, QL:]) | ~vis[:, QL:]).all(1); return ok.float().mean().item(), (g[:, 0] == ids[:, QL]).float().mean().item()
@torch.no_grad()
def damage():
    """perplexity, KL from the untouched model and top-1 agreement on book text that no rule ever trains on"""
    nll = kl = ag = 0.0
    for s in range(0, len(HO), 6):
        w = HO[s:s+6]; b = m.logits(hoH[s:s+6]).log_softmax(-1); p = m.logits(m.states(w)[-1]).log_softmax(-1)
        nll -= p[:, :-1].gather(2, w[:, 1:, None]).sum().item(); kl += (b.exp() * (b - p)).sum().item(); ag += (b.argmax(-1) == p.argmax(-1)).sum().item()
    return math.exp(nll / (len(HO)*63)), kl / HO.numel(), ag / HO.numel()
@torch.no_grad()
def measure(k):
    al = torch.arange(n); X, _ = walk(al); e = {"step": k}
    e["exact"], e["first"] = recite(); lg = m.logits(X[-1])[:, :-1]; ok = lg.argmax(-1) == ids[:, 1:]; e["tf"] = (ok & pred[:, :-1]).sum().item() / pred.sum().item()
    # distance to the teacher at the rows that predict the answer, as deployed, relative to the untouched model
    e["gap"] = [round((nm(X[i], Hn[i], pred.float()) / nm(cX[i], Hn[i], pred.float())).item(), 4) for i in range(1, NL+1)]
    if a.rule != "e2e":
        rl = "new" if a.rule == "mix" else a.rule; L = [sum(local(torch.arange(s, min(s+48, n)), rl, None)[i].item()*len(range(s, min(s+48, n))) for s in range(0, n, 48))/n for i in range(NL)] if n <= 48 else None
        if L is None:
            parts = [(len(range(s, min(s+48, n))), [x.item() for x in local(torch.arange(s, min(s+48, n)), rl)]) for s in range(0, n, 48)]; L = [sum(c*x[i] for c, x in parts)/n for i in range(NL)]
        e["loss"] = [round(x, 5) for x in L]
    e["ppl"], e["kl"], e["agree"] = damage()
    return e
opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/a.warm) * (1 if a.const else 1 - 0.9*s/a.steps))
gen = torch.Generator().manual_seed(100+a.seed); hist = []; t0 = time.time(); order = []; tr = 0.0
e = measure(0); hist.append(e); l0 = e.get("loss"); print(f"[{a.rule} n{n} r{a.r} s{a.seed} lr{a.lr} anchor{a.anchor}] base ppl {e['ppl']:.1f}", {k: v for k, v in e.items() if k != "gap"}, flush=True)
for k in range(1, a.steps+1):
    if len(order) < a.mb: order += torch.randperm(n, generator=gen).tolist()
    idx = torch.tensor(order[:a.mb]); order = order[a.mb:]; ts = time.time()
    if a.rule == "e2e":
        X, _ = walk(idx); w = pred[idx]; loss = F.kl_div(m.logits(X[-1][w]).log_softmax(-1), m.logits(Hn[-1][idx][w]).log_softmax(-1), log_target=True, reduction="batchmean")
    else: loss = sum(local(idx, a.rule if a.rule != "mix" else ("new" if k % 2 else "ownall")))
    if a.anchor: loss = loss + a.anchor * anchor_loss(k, a.rule if a.rule != "mix" else "new")
    loss.backward(); torch.nn.utils.clip_grad_norm_(params, 1e9 if a.rule != "e2e" else 1.0); opt.step(); sched.step(); opt.zero_grad(set_to_none=True); tr += time.time()-ts
    if k % a.every == 0 or k == a.steps:
        e = measure(k); left = (sum(x/y for x, y in zip(e["loss"], l0))/NL) if l0 else None; e["left"] = left; hist.append(e)
        print(f"  {k:4d} exact {e['exact']:.3f} first {e['first']:.2f} tf {e['tf']:.3f} left {left if left is None else round(left, 4)} gap mean {sum(e['gap'])/NL:.3f} last {e['gap'][-1]:.3f} | ppl {e['ppl']:.1f} kl {e['kl']:.3f} agree {e['agree']:.3f} | {tr/k:.2f} s/step", flush=True)
        if e["exact"] == 1.0 and len(hist) > 3 and hist[-2]["exact"] == 1.0 and not a.tag.startswith("full"): break
from probe import probes
pr = probes(m, d, n); print("   probes", pr, flush=True)
rec = vars(a) | {"probe": pr, "base_ppl": hist[0]["ppl"], "hist": hist, "seconds": round(time.time()-t0)}; open(a.out, "a").write(json.dumps(rec) + "\n")
if a.save: torch.save({k: (x.detach(), y.detach()) for k, (x, y) in m.lora.items()}, a.save)
