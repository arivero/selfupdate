"""GPT-1 (OpenAI 2018, 12 blocks, 768 wide) from the original weights, with LoRA on q, o and both MLP matrices.
K and V projections are never adapted, in any training rule, so that all rules train the same parameters."""
import json, math, re, functools
import numpy as np, torch, torch.nn.functional as F
import os; SRC = os.environ.get("GPT1_DIR", "finetune-transformer-lm/model").rstrip("/") + "/"
NL, D, H = 12, 768, 12
class Tok:
    def __init__(s):
        s.enc = json.load(open(SRC + "encoder_bpe_40000.json")); s.dec = {v: k for k, v in s.enc.items()}
        m = open(SRC + "vocab_40000.bpe", encoding="utf-8").read().split("\n")[1:-1]
        s.rank = {tuple(x.split()): i for i, x in enumerate(m)}
    @functools.lru_cache(None)
    def bpe(s, w):
        w = tuple(w[:-1]) + (w[-1] + "</w>",)
        while len(w) > 1:
            best = min(((s.rank.get(p, 1e9), i) for i, p in enumerate(zip(w, w[1:]))))
            if best[0] == 1e9: break
            a, b = w[best[1]], w[best[1]+1]; out, i = [], 0
            while i < len(w):
                if i < len(w)-1 and w[i] == a and w[i+1] == b: out.append(a+b); i += 2
                else: out.append(w[i]); i += 1
            w = tuple(out)
        return w
    def __call__(s, text):
        text = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u2014", "-")
        return [s.enc.get(t, 0) for w in re.findall(r"[a-z]+(?:'[a-z]+)?|[0-9]+|[^\w\s]", text) for t in s.bpe(w)]
    def text(s, ids): return "".join(s.dec[int(i)] for i in ids).replace("</w>", " ").strip()
def load():
    shapes = json.load(open(SRC + "params_shapes.json"))
    flat = np.concatenate([np.load(SRC + f"params_{n}.npy", allow_pickle=False) for n in range(10)])
    sizes = [int(np.prod(s)) for s in shapes]; assert sum(sizes) == flat.size, (sum(sizes), flat.size)
    P = [torch.from_numpy(x.reshape(s).copy()).squeeze(0) if len(s) == 3 else torch.from_numpy(x.reshape(s).copy())
         for x, s in zip(np.split(flat, np.cumsum(sizes)[:-1]), shapes)]
    W = {"pos": P[0], "tok": P[1], "h": []}; P = P[2:]; assert len(P) == NL * 12
    for i in range(NL):
        p = P[12*i:12*i+12]; W["h"].append(p)
    return W, shapes
torch.set_num_threads(2)
def ln(x, g, b): return F.layer_norm(x, (D,), g, b, 1e-5)
def lora_init(r, seed=0, blocks=range(NL)):
    gen = torch.Generator().manual_seed(seed); out = {}
    for i in blocks:
        for n, (a, b) in {"q": (D, D), "o": (D, D), "fc": (D, 4*D), "pj": (4*D, D)}.items():
            A = torch.randn(a, r, generator=gen) / math.sqrt(a); out[i, n] = (A.requires_grad_(), torch.zeros(r, b, requires_grad=True))
    return out
class GPT1:
    def __init__(s, scale=1.0):
        s.W, _ = load(); s.scale = scale; s.lora = {}
        s.qw, s.kvw = [], []
        for p in s.W["h"]:
            s.qw.append((p[0][:, :D].contiguous(), p[1][:D])); s.kvw.append((p[0][:, D:].contiguous(), p[1][D:]))
    def lin(s, x, w, b, key, on):
        y = torch.addmm(b, x.reshape(-1, x.shape[-1]), w).view(*x.shape[:-1], w.shape[1])
        if on and key in s.lora:
            A, B = s.lora[key]; y = y + (x @ A) @ B * s.scale
        return y
    def block(s, i, x, mask=None, on=True, kvx=None, rows=None):
        """x: states entering block i. kvx: states that K and V are read from (default x). rows: query rows only."""
        p = s.W["h"][i]; kvx = x if kvx is None else kvx; xq = x if rows is None else x[:, rows]
        B, T, S = xq.shape[0], xq.shape[1], kvx.shape[1]
        q = s.lin(xq, *s.qw[i], (i, "q"), on).view(B, T, H, -1).transpose(1, 2)
        kv = s.lin(kvx, *s.kvw[i], None, False).view(B, S, 2, H, -1).permute(2, 0, 3, 1, 4)
        if mask is None and rows is None: a = F.scaled_dot_product_attention(q, kv[0], kv[1], is_causal=True)
        else: a = F.scaled_dot_product_attention(q, kv[0], kv[1], attn_mask=mask)
        a = s.lin(a.transpose(1, 2).reshape(B, T, D), p[2], p[3], (i, "o"), on)
        n = ln(xq + a, p[4], p[5])
        m = s.lin(F.gelu(s.lin(n, p[6], p[7], (i, "fc"), on), approximate="tanh"), p[8], p[9], (i, "pj"), on)
        return ln(n + m, p[10], p[11])
    def embed(s, ids, pos): return s.W["tok"][ids] + s.W["pos"][pos]
    def states(s, ids, pos=None, mask=None, on=True):
        pos = torch.arange(ids.shape[1])[None] if pos is None else pos
        h = [s.embed(ids, pos)]
        for i in range(NL): h.append(s.block(i, h[-1], mask, on))
        return h
    def logits(s, h): return h @ s.W["tok"].T
    @torch.no_grad()
    def greedy(s, ids, n, pos=None, on=True):
        ids = ids.clone(); pos = torch.arange(ids.shape[1])[None].expand_as(ids).clone() if pos is None else pos.expand_as(ids).clone()
        for _ in range(n):
            nx = s.logits(s.states(ids, pos, on=on)[-1][:, -1]).argmax(-1, keepdim=True)
            ids = torch.cat([ids, nx], 1); pos = torch.cat([pos, pos[:, -1:] + 1], 1)
        return ids[:, -n:]
