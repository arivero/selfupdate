"""Fast version of scripts/solve_block_memory.py for many runs on a CPU: float32, padded batches, a memory as weight changes of down_proj that can be put on and off.
Same equation: from the bottom block up, the change of the MLP output matrix that moves every token the student sees to the teacher's state, each token relative to its own size; blocks read what the solved blocks below really produce."""
import json, math, os, re, sys, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_num_threads(int(os.environ.get("T", 2))); torch.set_grad_enabled(False)
from places import SMOLLM2 as BASE, ROOT, WORK as HERE; REPO = str(ROOT); os.makedirs(HERE, exist_ok=True)
tok = AutoTokenizer.from_pretrained(BASE); END = tok.convert_tokens_to_ids("<|im_end|>"); SYS = "You are a helpful assistant."
enc = lambda s: tok(s, add_special_tokens=False).input_ids
def load(): return AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval()
A = f"<|im_start|>system\n{SYS}"; MEM = "\n\nYou remember this text word for word:\n"; READ = "\n\nYou remember this text:\n"
tail = lambda q: f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def item(key, text, answer=None):              # (teacher ids, rows the student sees, start of the answer in the student's ids)
    a, p, b = enc(A), enc(MEM + text), enc(tail(key)); x = answer if answer is not None else enc(text) + [END]
    return a + p + b + x, list(range(len(a))) + list(range(len(a)+len(p), len(a)+len(p)+len(b)+len(x))), len(a)+len(b)
def batches(lens, budget=4096):
    order = sorted(range(len(lens)), key=lambda i: lens[i]); out = [[]]
    for i in order:
        if out[-1] and (len(out[-1])+1)*lens[i] > budget: out.append([])
        out[-1].append(i)
    return out
class Stack:
    def __init__(s, m): s.m = m; s.layers = m.model.layers; s.keys = None; s.W = [l.mlp.down_proj.weight.data.clone() for l in s.layers]; [l.mlp.down_proj.register_forward_pre_hook(s.hook) for l in s.layers]
    def hook(s, _m, a):
        if s.keys is not None: s.keys.append(a[0])
    def rope(s, n): return s.m.model.rotary_emb(torch.zeros(1), torch.arange(n)[None])
    def step(s, L, h):                         # right-padded batches need only the causal mask
        pos = torch.arange(h.shape[1])[None]; o = s.layers[L](h, attention_mask=None, position_ids=pos, position_embeddings=s.rope(h.shape[1])); return o[0] if isinstance(o, tuple) else o
    def keyed(s, L, h): s.keys = []; o = s.step(L, h); k, s.keys = s.keys[0], None; return k, o
    def put(s, mem=None):                      # memory on (or off)
        for L, l in enumerate(s.layers): l.mlp.down_proj.weight.data.copy_(s.W[L] if mem is None else s.W[L] + (mem[L][0] @ mem[L][1]).T if isinstance(mem[L], tuple) else s.W[L] + mem[L].T)
def size(x): q = x.square().mean(-1); return q.clamp_min(1e-3*q.median()).clamp_min(1e-12)
def pad(X, n=None): n = n or max(map(len, X)); return torch.tensor([x + [END]*(n-len(x)) for x in X])
class Task:
    """Teacher states of a set of items and of the ordinary text, computed once for several solves."""
    def __init__(s, st, items, windows=None):
        s.st, s.items = st, items; s.B = batches([len(t) for t, _, _ in items]); s.n = [len(v) for _, v, _ in items]; s.T = sum(s.n); E = st.m.model.embed_tokens
        s.index = []; s.start = []; s.want = [[] for _ in st.layers]
        for b in s.B:
            h = E(pad([items[i][0] for i in b])); w = max(s.n[i] for i in b); seen = torch.tensor([items[i][1] + [items[i][1][-1]]*(w-s.n[i]) for i in b]); mask = torch.tensor([[True]*s.n[i] + [False]*(w-s.n[i]) for i in b])
            s.index.append(mask); s.start.append(torch.gather(h, 1, seen[..., None].expand(-1, -1, h.shape[-1])))
            for L in range(len(st.layers)): h = st.step(L, h); s.want[L].append(torch.gather(h, 1, seen[..., None].expand(-1, -1, h.shape[-1]))[mask])
        s.want = [torch.cat(w) for w in s.want]; s.P = None
        if windows is not None:
            s.P = E(windows); s.keep = []; h = s.P
            for L in range(len(st.layers)): h = torch.cat([st.step(L, x) for x in h.split(16)]); s.keep.append(h.flatten(0, 1))
    def spread(s, flat):                           # the rows of all items back into the padded batches
        out = []; at = 0
        for m in s.index: x = torch.zeros(*m.shape, flat.shape[1]); n = int(m.sum()); x[m] = flat[at:at+n]; at += n; out.append(x)
        return out
    def solve(s, rank=None, mu=0.0, lam=1e-5, unknowns=None, seed=0, active=None, inputs="own"):   # active: blocks that get an equation (default all); inputs: own (v5's rule) or teacher (v4.6's)
        st = s.st; S = list(s.start); P = s.P if mu > 0 else None; mem = []; H = s.want[0].shape[1]; rank = H if rank is None else rank; g = torch.Generator().manual_seed(seed); left = []
        for L in range(len(st.layers)):
            if inputs == "teacher" and L > 0: S = s.spread(s.want[L-1])
            K, O = zip(*[st.keyed(L, h) for h in S]); k = torch.cat([x[m] for x, m in zip(K, s.index)]); o = torch.cat([x[m] for x, m in zip(O, s.index)]); want = s.want[L]; w = 1/size(want)
            if active is not None and L not in active: mem.append(torch.zeros(k.shape[1], H)); S = list(O); s_ = ((o-want).square().mean(-1)*w).mean().item(); left.append(s_); continue
            M = k.shape[1]; use = torch.arange(M) if unknowns is None else torch.randperm(M, generator=g)[:unknowns].sort().values
            q = (k[:, use]*w.sqrt()[:, None]).double(); c = ((want-o)*w.sqrt()[:, None]).double(); G = q.T @ q; X = q.T @ c
            if P is not None:
                kp, op = zip(*[st.keyed(L, x) for x in P.split(16)]); kp, op = torch.cat(kp).flatten(0, 1), torch.cat(op).flatten(0, 1); wp = (mu*s.T/len(kp)/size(s.keep[L])).sqrt()[:, None]
                qp = (kp[:, use]*wp).double(); cp = ((s.keep[L]-op)*wp).double(); G += qp.T @ qp; X += qp.T @ cp
            G.diagonal().add_(lam*G.diagonal().mean()); F = torch.cholesky_solve(X, torch.linalg.cholesky(G))
            if rank < H: V = torch.linalg.eigh(F.T @ (G @ F))[1][:, -rank:]; F = (F @ V) @ V.T
            D = torch.zeros(M, H); D[use] = F.float(); mem.append(D); S = [x + y @ D for x, y in zip(O, K)]
            if P is not None: P = (op + kp @ D).view(-1, s.P.shape[1], H)
            left.append(((o + k @ D - want).square().mean(-1)*w).mean().item())
        s.left = left; return mem
@torch.inference_mode()
def greedy(m, prompts, limits, bs=24):
    order = sorted(range(len(prompts)), key=lambda i: (limits[i], len(prompts[i]))); out = [None]*len(prompts)
    for b in range(0, len(order), bs):
        ix = order[b:b+bs]; w = max(len(prompts[i]) for i in ix); ids = torch.tensor([[END]*(w-len(prompts[i])) + prompts[i] for i in ix]); mask = torch.tensor([[0]*(w-len(prompts[i])) + [1]*len(prompts[i]) for i in ix])
        g = m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max(limits[i] for i in ix), do_sample=False, eos_token_id=END, pad_token_id=END)[:, w:].tolist()
        for i, r in zip(ix, g): out[i] = r[:r.index(END)+1] if END in r else r
    return out
def recite(st, items, bs=24):                  # what the memory says for every key, and how many are word for word
    P = [[t[i] for i in v][:s] for t, v, s in items]; W = [[t[i] for i in v][s:] for t, v, s in items]; G = greedy(st.m, P, [len(w)+4 for w in W], bs); return G, [g == w for g, w in zip(G, W)]
def windows(paths=(REPO + "/data/squad/chats_smollm2.txt", REPO + "/data/eval/wikitext2_val_v1.txt"), n=48, w=128):
    out = []
    for p in paths: ids = enc(open(p, encoding="utf-8").read()[-250000:]); B = [ids[i:i+w] for i in range(0, len(ids)-w+1, w)]; B = B[:int(.85*len(B))]; k = n//len(paths); out += [B[i*len(B)//k] for i in range(k)]
    return torch.tensor(out)
