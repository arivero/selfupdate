"""Where does the error behind a layer come from? For a taught model (adapters in the format of the PEFT library), one layer after the other:
  start   the error behind the untaught layer if it reads the student's states
  taught  the same behind the taught layer
  clean   the error behind the taught layer if it reads the teacher's own states: what the lesson has bent in the layer itself
  in      the error in front of it
  passed  what the untaught layer makes of the error in front of it, F(student's states) - F(teacher's states), in the measure behind the layer. It has two reasons:
          weight  the same error measured against the state behind the layer, which can be smaller than the one in front (passed on unchanged by the residual stream)
          layer   passed / weight: what the layer itself adds to the error or takes from it
usage: amplify.py MODEL ADAPTERS [PASSAGES]"""
import os, sys
from bigmem import *
from capacity import taught, KEEP
from safetensors.torch import load_file

net = Net(sys.argv[1]); N = int(sys.argv[3]) if len(sys.argv) > 3 else 32; items = [net.shown(p["key"], p["text"]) for p in taught(net)[:KEEP][:N]]; X = load_file(sys.argv[2] + "/adapter_model.safetensors"); cfg = json.loads(open(sys.argv[2] + "/adapter_config.json").read()); SCALE = cfg["lora_alpha"] / cfg["r"]
E, END = net.embed(), net.end; TB = batches([len(t) for t, _, _ in items], 16384); T = [F.embedding(pad([items[i][0] for i in b], END), E).float() for b in TB]; S = [F.embedding(torch.tensor([t[k] for k in v], device=DEV), E).float() for t, v, _ in items]
size_ = lambda Y: 1e-3 * torch.cat([y.square().mean(-1) for y in Y]).median(); before = None; stack = lambda X: torch.nn.utils.rnn.pad_sequence(X, batch_first=True); SB = batches([len(v) for _, v, _ in items], 16384)


def through(l, S):
    out = [None] * N
    for b in SB:
        o = net.step(l, stack([S[i] for i in b]))
        for r, i in enumerate(b): out[i] = o[r, :len(S[i])].clone()
    return out


def error(A, Y):
    lo = size_(Y); return sum(((a - y).square().mean(-1) / y.square().mean(-1).clamp_min(lo)).mean().item() for a, y in zip(A, Y)) / N


rows = []
for L in range(net.n):
    l = net.block(L); Y, I = [None] * N, [None] * N
    for b, ix in enumerate(TB):
        for r, i in enumerate(ix): I[i] = T[b][r, torch.tensor(items[i][1], device=DEV)]
        T[b] = net.step(l, T[b])
        for r, i in enumerate(ix): Y[i] = T[b][r, torch.tensor(items[i][1], device=DEV)]
    fs, fi = through(l, S), through(l, I); lo = size_(Y); w = [1 / y.square().mean(-1).clamp_min(lo) for y in Y]; by = lambda D: sum((d.square().mean(-1) * q).mean().item() for d, q in zip(D, w)) / N
    passed, same = by([a - b for a, b in zip(fs, fi)]), by([a - b for a, b in zip(S, I)]); e_in, start = error(S, I) if L else 0.0, error(fs, Y); bare = error(fi, Y)          # the teacher's own states without the passage in front: what attention misses
    for name in SEVEN:
        m = getattr(l.mlp if name in SEVEN[4:] else l.self_attn, name); key = f"base_model.model.model.layers.{L}.{'mlp' if name in SEVEN[4:] else 'self_attn'}.{name}"
        if key + ".lora_A.weight" in X: m.weight = torch.nn.Parameter((m.weight.float() + SCALE * X[key + ".lora_B.weight"].to(DEV).float() @ X[key + ".lora_A.weight"].to(DEV).float()), requires_grad=False)
    clean = error(through(l, I), Y); S = through(l, S); taught_ = error(S, Y); rows.append((e_in, bare, start, clean, taught_, passed, same)); del l
print(f"{net.name}, {N} passages, errors in thousandths\nlayer   in front | teacher's states: untaught  taught | student's states: untaught  taught | passed on = in front x weight x layer")
for L, r in enumerate(rows):
    print(f"{L + 1:5d} {1000 * r[0]:10.2f} | {1000 * r[1]:26.2f} {1000 * r[3]:7.2f} | {1000 * r[2]:26.2f} {1000 * r[4]:7.2f} | {1000 * r[5]:9.2f} = {1000 * r[0]:8.2f} x {r[6] / r[0] if r[0] else 0:6.2f} x {r[5] / r[6] if r[6] else 0:5.2f}")
print("mean of the layers 2 to the last but one: weight %.2f, layer %.2f" % tuple(math.exp(sum(math.log(f(r)) for r in rows[1:-1]) / (len(rows) - 2)) for f in (lambda r: r[6] / r[0], lambda r: r[5] / r[6])))
