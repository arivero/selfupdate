"""Which layers look at the text in the prompt? For a model that recites passages it finds in its prompt, layer by layer:
  share    how much of the attention of the answer's tokens goes to the text (mean of the heads, and every head)
  missing  what the layer puts out differently in the student's place, that is with the teacher's states in front of it, but without the rows of the text. This is what a lesson asks the layer to learn.
           Mean over the tokens of question and answer, relative to the size of the output. No token counts more than its own size (1): in some layers a few
           tokens without content become giants, a hundred times their size, if the text is missing, and would decide the mean alone. giants: how many do
  learned  how much of that a taught layer puts out by itself (only with adapters)
  hidden   the same as missing, but the text is hidden and every token keeps its place
  only, from, upto   how sure the model still is of the passage if the text is hidden in this layer only, from this layer on, or up to this layer (mean log-probability of its tokens, and passages recited)
Hiding: the question and the answer may not attend to the text and to the finished recitations behind it; nothing else changes, not even a position.
usage: attends.py MODEL [ADAPTERS or -] [PASSAGES] [PASSAGES for the three curves]          writes attends_MODEL.json into the work folder
The curves need the whole model on the card, in 16 bits. With 0 passages for them one block at a time is enough."""
import gc, json, os, sys
from bigmem import *
from capacity import taught, KEEP
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

name, adapters = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] != "-" else None; N = int(sys.argv[3]) if len(sys.argv) > 3 else 32; FEW = int(sys.argv[4]) if len(sys.argv) > 4 else 16
net = Net(name); t0 = time.time(); n = net.n; items = [net.shown(p["key"], p["text"]) for p in taught(net)[:KEEP][:N]]; out = WORK; W = net.head_weight() if FEW else None; E = net.embed(); layers = [net.block(L) for L in range(n)] if FEW else None
gap = lambda v: next(i for i, (a, b) in enumerate(zip(v, v[1:]), 1) if b != a + 1); B = []                                       # where the text begins: the first row that the student does not have
for ix in batches([len(t) for t, _, _ in items], 5000 if net.H < 1500 else 2500 if net.H < 2500 else 1):
    X = pad([items[i][0] for i in ix], net.end); T = X.shape[1]; a = [gap(items[i][1]) for i in ix]; c = [items[i][1][k] for i, k in zip(ix, a)]; r = torch.arange(T, device=DEV); causal = r[:, None] >= r[None]
    hide = torch.stack([(r[:, None] >= e) & (r[None] >= s) & (r[None] < e) for s, e in zip(a, c)]); B.append(dict(ix=ix, h=F.embedding(X, E).float(), hidden=(causal & ~hide)[:, None], a=a, c=c, ends=[len(items[i][0]) for i in ix], first=[items[i][1][items[i][2]] for i in ix]))
del E


def step(L, h, mask=None, layer=None):
    layer = layer or (layers[L] if layers else now[L])
    pos = torch.arange(h.shape[1], device=DEV)[None]; o = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=net.rot(h, pos)); return o[0] if isinstance(o, tuple) else o


def learned_layer(L):
    from safetensors import safe_open as so
    cfg = json.loads(open(f"{adapters}/adapter_config.json", encoding="utf-8").read()); s = cfg["lora_alpha"] / cfg["r"]; l = net.block(L); size_ = {}
    with so(f"{adapters}/adapter_model.safetensors", "pt", device=DEV) as f:
        for w in SEVEN:
            part = "mlp" if w in SEVEN[4:] else "self_attn"; k = f"base_model.model.model.layers.{L}.{part}.{w}"; m = getattr(getattr(l, part), w); d = s * f.get_tensor(k + ".lora_B.weight").float() @ f.get_tensor(k + ".lora_A.weight").float()
            size_[w] = (d.square().sum().item(), m.weight.float().square().sum().item()); m.weight = torch.nn.Parameter(m.weight.float() + d, requires_grad=False)
    return l, size_


def score(h, b):
    """mean log-probability of the passage's tokens, and passages without a mistake"""
    lp, ok = [], []
    for r, i in enumerate(b["ix"]):
        z = logits(net.final_norm(h[r, b["first"][r] - 1:b["ends"][r] - 1].float()), W); y = torch.tensor(items[i][0][b["first"][r]:], device=DEV); lp.append(z.log_softmax(-1).gather(1, y[:, None]).mean().item()); ok.append(bool((z.argmax(-1) == y).all()))
    return lp, ok


R = dict(model=name, layers=n, passages=N, few=0, adapters=adapters, share=[], heads=[], first_token=[], missing=[], hidden=[], giants=[], learned=[], change_attention=[], change_mlp=[]); states = [[b.pop("h").cpu()] for b in B]; now = {}
for L in range(n):
    now.clear(); l = A = None
    if not layers: gc.collect()                                                # a block refers to itself, so it stays on the card until this
    l = layers[L] if layers else now.setdefault(L, net.block(L)); A = l.self_attn; share, first, miss, rest, cut, giant = 0, 0, 0, 0, 0, 0; tl, sz = learned_layer(L) if adapters else (None, None)
    for b, S in zip(B, states):
        h = S[-1].to(DEV); x = l.input_layernorm(h); q, k = (f(x).view(*x.shape[:2], -1, A.head_dim) for f in (A.q_proj, A.k_proj)); q, k = (A.q_norm(q), A.k_norm(k)) if hasattr(A, "q_norm") else (q, k); q, k = q.transpose(1, 2), k.transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *net.rot(h, torch.arange(h.shape[1], device=DEV)[None])); k = k.repeat_interleave(q.shape[1] // k.shape[1], 1); o = step(L, h); m = step(L, h, b["hidden"]); own = torch.nn.utils.rnn.pad_sequence([h[r, torch.tensor(items[i][1], device=DEV)] for r, i in enumerate(b["ix"])], batch_first=True); s = step(L, own); g = step(L, own, None, tl) if tl is not None else None
        for r, i in enumerate(b["ix"]):
            rows = slice(b["first"][r] - 1, b["ends"][r] - 1); att = (q[r, :, rows] @ k[r, :, :b["ends"][r]].transpose(-1, -2) / math.sqrt(A.head_dim)).masked_fill(torch.arange(b["ends"][r], device=DEV)[None] > torch.arange(rows.start, rows.stop, device=DEV)[:, None], -1e9).softmax(-1)
            share = share + att[:, :, b["a"][r]:b["c"][r]].sum(-1).mean(1) / N; first += att[:, :, 0].mean().item() / N; seen = torch.arange(b["c"][r], b["ends"][r], device=DEV); w = 1 / floor(o[r, :b["ends"][r]].square().mean(-1))[seen]
            mine = slice(b["a"][r], len(items[i][1])); each = lambda z: (z - o[r, seen]).square().mean(-1) * w; far = lambda z: each(z).clamp_max(1).mean().item() / N; cut += far(m[r, seen]); miss += far(s[r, mine]); giant += int((each(s[r, mine]) > 10).sum()); rest += far(g[r, mine]) if g is not None else 0
        S.append(o.cpu())
        if not FEW: del S[0]
    R["share"].append(share.mean().item()); R["heads"].append([round(v, 4) for v in share.tolist()]); R["first_token"].append(first); R["missing"].append(miss); R["hidden"].append(cut); R["giants"].append(giant)
    if tl is not None:
        R["learned"].append(miss - rest); q = lambda names: math.sqrt(sum(sz[w][0] for w in names) / sum(sz[w][1] for w in names)); R["change_attention"].append(q(SEVEN[:4])); R["change_mlp"].append(q(SEVEN[4:])); del tl
now.clear(); W = net.head_weight() if W is None else W; base = [score(S[-1].to(DEV), b) for S, b in zip(states, B)]; R["seen"] = [sum(sum(x[0]) for x in base) / N, sum(sum(x[1]) for x in base)]
print(f"{name}: {N} passages, with the text in the prompt {R['seen'][1]} recited, log-probability {R['seen'][0]:.4f}; {time.time() - t0:.0f} s", flush=True)
use, got = [], 0
for j, b in enumerate(B):                                                          # the three curves on the first batches that make up FEW passages
    if got < FEW: use.append(j); got += len(b["ix"])
R["few"] = got; curves = {k: [[0.0, 0] for _ in range(n)] for k in ("only", "from", "upto")}
with torch.autocast("cuda", dtype=torch.bfloat16):
    for j in use:
        b, S = B[j], states[j]; low = S[0].to(DEV)
        for L in range(n):
            low = step(L, low, b["hidden"]); h = S[L].to(DEV); one = step(L, h, b["hidden"]); down = one; up = low
            for M in range(L + 1, n): one, down, up = step(M, one), step(M, down, b["hidden"]), step(M, up)
            for k, v in (("only", one), ("from", down), ("upto", up)): lp, ok = score(v.float(), b); curves[k][L][0] += sum(lp) / got; curves[k][L][1] += sum(ok)
R.update(curves if FEW else {}); out.mkdir(exist_ok=True, parents=True); (out / f"attends_{name}.json").write_text(json.dumps(R))
print(f"layer  share on text  strongest head | missing  learned (thousandths) |" + (f" hidden here only, from here on, up to here: recited of {got} (log-probability)" if FEW else ""))
for L in range(n): print(f"{L + 1:5d} {100 * R['share'][L]:10.1f}% {100 * max(R['heads'][L]):12.0f}% | {1000 * R['missing'][L]:8.2f} {1000 * R['learned'][L] if R['learned'] else float('nan'):8.2f} | " + "   ".join(f"{curves[k][L][1]:3d} ({curves[k][L][0]:7.3f})" for k in (("only", "from", "upto") if FEW else ())))
print(f"{time.time() - t0:.0f} s")
