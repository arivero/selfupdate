"""Layer-wise memory without training: at every block, solve one ridge equation for the MLP output matrix.
keys  = the block's 3072 hidden MLP activations, values = what must be added so that the block's output becomes the teacher's state.
law=teacher : every block reads the teacher's states (v4.6 rule; blocks independent, any order)
law=own     : one sweep from the bottom, every block reads what the already-solved blocks below really produce (v5 rule)
mu          : weight of ordinary text, whose outputs must not change (MEMIT's covariance term)"""
import argparse, json, time; from gpt1 import *
from data import SP, QL, TM
ap = argparse.ArgumentParser()
for k, v in dict(law="own", n=48, seed=0, mu=0.1, lam=1e-3, rows="vis", ntext=256, out="closed.jsonl", passes=1, rank=768, probe=0, pre=1, words=1, start="").items(): ap.add_argument("--"+k, type=type(v), default=v)
a = ap.parse_args(); torch.set_num_threads(2); d = torch.load(f"data_{a.seed}.pt"); m = GPT1(); n = a.n
ids, ln_, H_ = d["ids"][:n], d["len"][:n], d["h"][:, :n]; preH = d["pre_h"]; assert len(ids) == n
rowidx = torch.arange(TM)[None]; vis = rowidx < ln_[:, None]; ans = (rowidx >= QL) & vis; pred = (rowidx >= QL-1) & (rowidx < ln_[:, None]-1); pos = torch.arange(SP, SP+TM)[None]
JM = torch.cat([torch.ones(TM, SP, dtype=torch.bool), torch.ones(TM, TM, dtype=torch.bool).tril()], 1); use = {"vis": vis, "ans": ans, "pred": pred}[a.rows]
def parts(i, x, kvx=None, mask=None):
    """hidden MLP activations g, and z = the block's sum before its last normalisation"""
    p = m.W["h"][i]; B, T, _ = x.shape; kvx = x if kvx is None else kvx
    q = m.lin(x, *m.qw[i], None, False).view(B, T, H, -1).transpose(1, 2); kv = m.lin(kvx, *m.kvw[i], None, False).view(B, kvx.shape[1], 2, H, -1).permute(2, 0, 3, 1, 4)
    z = (F.scaled_dot_product_attention(q, kv[0], kv[1], is_causal=True) if mask is None else F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=mask)).transpose(1, 2).reshape(B, T, D)
    u = ln(x + m.lin(z, p[2], p[3], None, False), p[4], p[5]); g = F.gelu(torch.addmm(p[7], u.reshape(-1, D), p[6]), approximate="tanh").view(B, T, -1)
    return g, u + torch.addmm(p[9], g.reshape(-1, 4*D), p[8]).view(B, T, D)
def close(i, z): p = m.W["h"][i]; return ln(z, p[10], p[11])
def need(i, y, z):
    """smallest change of z after which the normalised output is y; and the scale of that row"""
    p = m.W["h"][i]; u = (y - p[11]) / p[10]; u = u - u.mean(-1, keepdim=True); u = u / u.pow(2).mean(-1, keepdim=True).sqrt(); c = z.mean(-1, keepdim=True)
    s = ((z - c) * u).mean(-1, keepdim=True).clamp_min(1e-3); return s * u + c - z, s
def nm(y, t, w): return ((y - t).pow(2).mean(-1) * w).sum() / (t.pow(2).mean(-1) * w).sum()
@torch.no_grad()
def walk(on=None):
    x, pre = m.embed(ids, pos), preH[0][None]; X = [x]
    for i in range(NL):
        g, z = parts(i, x, torch.cat([pre.expand(n, -1, -1), x], 1), JM); gp, zp = parts(i, pre); x, pre = close(i, z), close(i, zp); X.append(x)
    return X
from items import book
from data import SP as _S
K = a.pre; hol = book(Tok(), "holmes"); PRE = torch.stack([d["pre"]] + [torch.tensor(hol[2000+700*k: 2000+700*k+SP]) for k in range(K-1)])       # the probe's preambles are not among these
km = torch.arange(K).repeat_interleave(n); HK = H_.repeat(1, K, 1, 1); useK, idsK = use.repeat(K, 1), ids.repeat(K, 1)
with torch.no_grad():
    preK = torch.stack([h for h in m.states(PRE)]); ctx = lambda pre, x: torch.cat([pre[km], x], 1)
    cX = walk(); TX = d["anchor"][:a.ntext]; AH = m.states(TX); HO = d["heldout"]; hoH = m.states(HO)[-1]; t0 = time.time(); info = []
    if a.start:                                        # begin from a trained LoRA (merged); all reference states above are the untouched model's
        for (i, k), (A_, B_) in torch.load(a.start).items():
            dW = (A_ @ B_) * 2.0
            if k == "q": m.qw[i] = (m.qw[i][0] + dW, m.qw[i][1])
            else: j = {"o": 2, "fc": 6, "pj": 8}[k]; m.W["h"][i][j] = m.W["h"][i][j] + dW
    for ps in range(a.passes):
        x, pre, tx = m.embed(idsK, pos), preK[0], AH[0]
        for i in range(NL):
            if a.law == "teacher": x, pre, tx = HK[i], preK[i], AH[i]
            g, z = parts(i, x, ctx(pre, x), JM); gp, zp = parts(i, pre); gt, zt = parts(i, tx)
            before = nm(close(i, z), HK[i+1], useK.float()).item()
            R, s = need(i, HK[i+1], z); Rp, sp = need(i, preK[i+1], zp); Rt, st = need(i, AH[i+1], zt); w = useK
            K = [(g[w] / s[w], R[w] / s[w], 1.0), ((gp / sp).flatten(0, 1), (Rp / sp).flatten(0, 1), n**0.5), (gt.flatten(0, 1) / st.flatten(0, 1), Rt.flatten(0, 1) / st.flatten(0, 1), (a.mu * useK.sum().item() / tx[..., 0].numel())**0.5 if a.mu else 0.0)]
            A = sum((c*c) * (G.T @ G) for G, _, c in K if c).double(); Bm = sum((c*c) * (G.T @ Y) for G, Y, c in K if c).double(); A += a.lam * A.diagonal().mean() * torch.eye(len(A), dtype=torch.double)
            W_ = torch.linalg.solve(A, Bm)
            if a.rank < 768: V_ = torch.linalg.eigh(W_.T @ (A @ W_))[1][:, -a.rank:]; W_ = (W_ @ V_) @ V_.T        # best rank-r answer to the same equation
            W_ = W_.float(); m.W["h"][i][8] = m.W["h"][i][8] + W_                             # only this matrix changes, so g stays valid
            z, zp, zt = z + g @ W_, zp + gp @ W_, zt + gt @ W_
            after = nm(close(i, z), HK[i+1], useK.float()).item(); info.append((round(before, 4), round(after, 4)))
            x, pre, tx = close(i, z), close(i, zp), close(i, zt)
    sec = time.time() - t0
    # recitation: greedy, full recomputation of the short sequences with a cached preamble
    P = [preH[0][None]]
    for i in range(NL): P.append(close(i, parts(i, P[-1])[1]))
    cur = ids[:, :QL].clone()
    for t in range(TM-QL):
        L = cur.shape[1]; x = m.embed(cur, pos[:, :L])
        for i in range(NL): x = close(i, parts(i, x, torch.cat([P[i].expand(n, -1, -1), x], 1), JM[:L, :SP+L])[1])
        cur = torch.cat([cur, m.logits(x[:, -1]).argmax(-1, keepdim=True)], 1)
    ok = ((cur[:, QL:TM] == ids[:, QL:]) | ~vis[:, QL:]).all(1).float().mean().item(); X = walk(); lg = m.logits(X[-1])[:, :-1]; tf = ((lg.argmax(-1) == ids[:, 1:]) & pred[:, :-1]).sum().item() / pred.sum().item()
    nll = kl = ag = 0.0
    for s in range(0, len(HO), 6):
        w = HO[s:s+6]; b = m.logits(hoH[s:s+6]).log_softmax(-1); p = m.logits(m.states(w)[-1]).log_softmax(-1); nll -= p[:, :-1].gather(2, w[:, 1:, None]).sum().item(); kl += (b.exp()*(b-p)).sum().item(); ag += (b.argmax(-1) == p.argmax(-1)).sum().item()
    gap = [round((nm(X[i], H_[i], pred.float()) / nm(cX[i], H_[i], pred.float())).item(), 4) for i in range(1, NL+1)]
r = vars(a) | {"tokens": int(use.sum()), "exact": ok, "tf": tf, "ppl": math.exp(nll/(len(HO)*63)), "kl": kl/HO.numel(), "agree": ag/HO.numel(), "gap": gap, "blocks": info, "seconds": round(sec, 1)}
if a.probe:
    from probe import probes; r["probe"] = probes(m, d, n)
open(a.out, "a").write(json.dumps(r) + "\n")
print(f"{a.law:7s} n{n:3d} ({r['tokens']} tokens) mu {a.mu:<4g} rank {a.rank:3d} preambles {a.pre} start {a.start or "-"} | exact {ok:.3f} tf {tf:.3f} | ppl {r['ppl']:.1f} kl {r['kl']:.3f} agree {r['agree']:.3f} | gap mean {sum(gap)/NL:.3f} last {gap[-1]:.3f} | solved in {sec:.0f} s", r.get("probe", ""), flush=True)
