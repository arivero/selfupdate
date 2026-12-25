"""GPT-1 with the same passages, the same equation and the same measure as mem.py/capacity.py. Differences: learned position numbers (the student's tokens keep the teacher's) and a normalisation after
the MLP (the equation asks for the smallest change of the sum before it, relative to that sum's scale, as in paper 3)."""
import json, math, os, re, sys, time, random
from places import P3; sys.path.insert(0, str(P3 / "gpt1"))      # GPT1_DIR: the released weights, see ../paper3_programs/gpt1
import torch, torch.nn.functional as F
from gpt1 import GPT1, Tok, ln, NL, D
torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("T", 2))); tk = Tok(); HEADS = 12
def passage(p): return tk(p["text"])
def key(p, k): return tk(f'the text " {" ".join(p["text"].split()[:k])} " reads :')
START = tk("this is a book of short texts . every text is repeated word for word .")
def shown(q, x, k=2):                          # teacher ids, rows the student sees, start of the text in the student's ids
    ctx = (q + x)*(k+1); full = START + ctx + q + x; return full, list(range(len(START))) + list(range(len(START)+len(ctx), len(full))), len(START)+len(q)
def pad(X): n = max(map(len, X)); return torch.tensor([x + [0]*(n-len(x)) for x in X])
def batches(lens, budget=6000):
    order = sorted(range(len(lens)), key=lambda i: lens[i]); out = [[]]
    for i in order:
        if out[-1] and (len(out[-1])+1)*lens[i] > budget: out.append([])
        out[-1].append(i)
    return out
def parts(m, i, x):                            # MLP activations, and the block's sum before its last normalisation
    p = m.W["h"][i]; B, T, _ = x.shape; q = m.lin(x, *m.qw[i], None, False).view(B, T, HEADS, -1).transpose(1, 2); kv = m.lin(x, *m.kvw[i], None, False).view(B, T, 2, HEADS, -1).permute(2, 0, 3, 1, 4)
    z = F.scaled_dot_product_attention(q, kv[0], kv[1], is_causal=True).transpose(1, 2).reshape(B, T, D); u = ln(x + m.lin(z, p[2], p[3], None, False), p[4], p[5])
    g = F.gelu(torch.addmm(p[7], u.reshape(-1, D), p[6]), approximate="tanh").view(B, T, -1); return g, u + torch.addmm(p[9], g.reshape(-1, 4*D), p[8]).view(B, T, D)
def close(m, i, z): p = m.W["h"][i]; return ln(z, p[10], p[11])
def need(m, i, y, z):                          # smallest change of z after which the normalised output is y; and that row's scale
    p = m.W["h"][i]; u = (y - p[11]) / p[10]; u = u - u.mean(-1, keepdim=True); u = u / u.pow(2).mean(-1, keepdim=True).sqrt(); c = z.mean(-1, keepdim=True)
    s = ((z - c) * u).mean(-1, keepdim=True).clamp_min(1e-3); return s * u + c - z, s
class Task:
    def __init__(s, m, items, windows=None):
        s.m, s.items = m, items; s.B = batches([len(t) for t, _, _ in items]); s.n = [len(v) for _, v, _ in items]; s.T = sum(s.n); s.start = []; s.mask = []; s.want = [[] for _ in range(NL)]
        for b in s.B:
            ids = pad([items[i][0] for i in b]); h = m.embed(ids, torch.arange(ids.shape[1])[None]); w = max(s.n[i] for i in b); seen = torch.tensor([items[i][1] + [items[i][1][-1]]*(w-s.n[i]) for i in b]); take = lambda h: torch.gather(h, 1, seen[..., None].expand(-1, -1, D))
            s.mask.append(torch.tensor([[True]*s.n[i] + [False]*(w-s.n[i]) for i in b])); s.start.append(take(h))
            for L in range(NL): h = close(m, L, parts(m, L, h)[1]); s.want[L].append(take(h)[s.mask[-1]])
        s.want = [torch.cat(w) for w in s.want]; s.P = None
        if windows is not None:
            h = s.P = m.embed(windows, torch.arange(windows.shape[1])[None]); s.keep = []
            for L in range(NL): h = close(m, L, parts(m, L, h)[1]); s.keep.append(h)
    def solve(s, rank=None, mu=0.0, lam=1e-5, unknowns=None, seed=0):
        m = s.m; S = list(s.start); P = s.P if mu > 0 else None; mem = []; rank = rank or D; gen = torch.Generator().manual_seed(seed); s.left = []
        for L in range(NL):
            K, Z = zip(*[parts(m, L, x) for x in S]); k = torch.cat([a[b] for a, b in zip(K, s.mask)]); z = torch.cat([a[b] for a, b in zip(Z, s.mask)]); R, c = need(m, L, s.want[L], z); M = k.shape[1]
            use = torch.arange(M) if unknowns is None else torch.randperm(M, generator=gen)[:unknowns].sort().values
            q = (k[:, use]/c).double(); y = (R/c).double(); G = q.T @ q; X = q.T @ y
            if P is not None: kp, zp = parts(m, L, P); Rp, cp = need(m, L, s.keep[L], zp); w = (mu*s.T/kp[..., 0].numel())**.5; qp = (kp[..., use]*w/cp).flatten(0, 1).double(); G += qp.T @ qp; X += qp.T @ (Rp*w/cp).flatten(0, 1).double()
            G.diagonal().add_(lam*G.diagonal().mean()); W = torch.cholesky_solve(X, torch.linalg.cholesky(G))
            if rank < D: V = torch.linalg.eigh(W.T @ (G @ W))[1][:, -rank:]; W = (W @ V) @ V.T
            d = torch.zeros(M, D); d[use] = W.float(); mem.append(d); S = [close(m, L, a + b @ d) for a, b in zip(Z, K)]
            if P is not None: P = close(m, L, zp + kp @ d)
            h = torch.cat([a[b] for a, b in zip(S, s.mask)]); s.left.append((((h-s.want[L]).pow(2).mean(-1))/s.want[L].pow(2).mean(-1)).mean().item())
        return mem
def run(m, items, mem=None):                   # share of tokens right with the text's own tokens read (all right = recited word for word)
    ex = ok = n = 0; per = []
    for b in batches([len(v) for _, v, _ in items]):
        w = max(len(items[i][1]) for i in b); ids = torch.tensor([[items[i][0][j] for j in items[i][1]] + [0]*(w-len(items[i][1])) for i in b]); pos = torch.tensor([items[i][1] + [items[i][1][-1]]*(w-len(items[i][1])) for i in b]); x = m.embed(ids, pos)
        for L in range(NL): g, z = parts(m, L, x); x = close(m, L, z if mem is None else z + g @ mem[L])
        for r, i in enumerate(b): t, v, s = items[i]; k = len(v)-s; e = m.logits(x[r, s-1:len(v)-1]).argmax(-1) == torch.tensor(t[-k:]); ex += bool(e.all()); ok += int(e.sum()); n += k; per.append(1.0 if e.all() else int((~e).nonzero()[0])/k)
    return ex, ok/n, sum(per)/len(per)
def teacher_right(m, items):
    out = [None]*len(items)
    for b in batches([len(t) for t, _, _ in items]):
        ids = pad([items[i][0] for i in b]); x = m.embed(ids, torch.arange(ids.shape[1])[None])
        for L in range(NL): x = close(m, L, parts(m, L, x)[1])
        for r, i in enumerate(b): t, v, s = items[i]; k = len(v)-s; out[i] = int((m.logits(x[r, len(t)-k-1:len(t)-1]).argmax(-1) != torch.tensor(t[-k:])).sum())
    return out
