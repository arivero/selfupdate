"""One block of a real model: the C code's output and gradients against PyTorch's automatic ones in 64 bits.
usage: block_against_torch.py LIBRARY MODEL_FOLDER [BLOCK]        LIBRARY: libblock_cpu.so or libblock_cuda.so (make libs)"""
import ctypes as C, json, math, sys, time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoConfig

lib, folder, L = C.CDLL(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 7
F, P, L_ = C.c_float, C.POINTER(C.c_float), C.c_long
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


class Matrix(C.Structure):
    _fields_ = [(x, P) for x in ("W", "A", "B", "dA", "dB")] + [("in_", L_), ("out", L_)]


class Block(C.Structure):
    _fields_ = [(x, L_) for x in ("width", "units", "heads", "groups", "d", "rank")] + [("eps", F), ("scale", F)] + [(x, P) for x in ("norm1", "norm2", "normq", "normk")] + [("m", Matrix * 7)] + [(x, P) for x in ("par", "grad", "mean", "square")] + [("pars", C.c_size_t)]


class Batch(C.Structure):
    _fields_ = [("texts", L_), ("rows", L_), ("start", C.POINTER(L_)), ("len", C.POINTER(L_))]


class Tape(C.Structure):
    _fields_ = [("rows", L_), ("longest", L_), ("weights", C.c_size_t)] + [(x, P) for x in "x y a q k Qn Kn sq sk v z p mid b sb g u m".split()] + [("low", P * 7)] + [(x, P) for x in "t dy db dm dz dQ dK dV dq dk dp target c err pos cs".split()] + [("learns", C.c_int)]


lib.card.restype = P; lib.card.argtypes = [C.c_size_t]; lib.move.argtypes = [P, P, C.c_size_t]; lib.ops_name.restype = C.c_char_p; lib.card_peak.restype = C.c_double
lib.tape_new.restype = C.POINTER(Tape); lib.tape_new.argtypes = [C.POINTER(Block), L_, C.c_size_t, L_, C.c_double, C.c_int]
lib.attention_room.restype = C.c_size_t; lib.attention_room.argtypes = [L_, C.c_double]; lib.adapters_new.argtypes = [C.POINTER(Block), L_, F, C.c_uint]; lib.miss.argtypes = [P, P, P, P, P, L_, L_]


def put(a):
    a = np.ascontiguousarray(a, dtype=np.float32); p = lib.card(a.size); lib.move(p, a.ctypes.data_as(P), a.size); return p


def load(p, a):
    a = np.ascontiguousarray(a, dtype=np.float32); lib.move(p, a.ctypes.data_as(P), a.size)


def get(p, *shape):
    a = np.empty(shape, dtype=np.float32); lib.move(a.ctypes.data_as(P), p, a.size); return torch.from_numpy(a).double()


cfg = AutoConfig.from_pretrained(folder); cfg._attn_implementation = "eager"
if cfg.model_type == "qwen3":
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as Layer, Qwen3RotaryEmbedding as Rot
else:
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer as Layer, LlamaRotaryEmbedding as Rot
index = folder / "model.safetensors.index.json"; files = json.loads(index.read_text())["weight_map"] if index.exists() else None
pre = f"model.layers.{L}."; state = {}
for f in sorted(set(files.values())) if files else ["model.safetensors"]:
    with safe_open(folder / f, "pt") as h:
        state |= {k[len(pre):]: h.get_tensor(k).double() for k in h.keys() if k.startswith(pre)}
torch.manual_seed(0); layer = Layer(cfg, 0).double().eval().requires_grad_(False); layer.load_state_dict(state)
H, d = cfg.hidden_size, getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads; rank, scale = 16, 2.0
lens = [37, 150, 1, 88]; start = [0, 37, 187, 188]; rows = sum(lens)
x, target, c = torch.randn(rows, H).double() * 3, torch.randn(rows, H).double(), torch.rand(rows).double() / rows

adapters = {}
for name in NAMES:
    m = layer.get_submodule(name); A = (torch.randn(m.in_features, rank).double() / math.sqrt(3 * rank)).requires_grad_(); B = (torch.randn(rank, m.out_features).double() * 0.01).requires_grad_(); adapters[name] = (A, B)
    m.forward = lambda h, W=m.weight, A=A, B=B: h @ W.T + scale * (h @ A) @ B
inv = 1 / cfg.rope_parameters["rope_theta"] ** (torch.arange(0, d, 2).double() / d) if hasattr(cfg, "rope_parameters") else 1 / cfg.rope_theta ** (torch.arange(0, d, 2).double() / d)
out = []
for s, n in zip(start, lens):
    a = torch.outer(torch.arange(n).double(), inv); a = torch.cat([a, a], -1)[None]; mask = torch.full((n, n), -torch.inf).double().triu(1)[None, None]
    o = layer(x[None, s:s + n], attention_mask=mask, position_embeddings=(a.cos(), a.sin())); out.append((o[0] if isinstance(o, tuple) else o).reshape(n, H))
y = torch.cat(out); loss = ((y - target).square().mean(-1) * c).sum(); loss.backward()

b = Block(width=H, units=cfg.intermediate_size, heads=cfg.num_attention_heads, groups=cfg.num_key_value_heads, d=d, eps=cfg.rms_norm_eps)
b.norm1, b.norm2 = put(state["input_layernorm.weight"]), put(state["post_attention_layernorm.weight"])
if "self_attn.q_norm.weight" in state:
    b.normq, b.normk = put(state["self_attn.q_norm.weight"]), put(state["self_attn.k_norm.weight"])
for i, name in enumerate(NAMES):
    W = state[name + ".weight"]; b.m[i].W, b.m[i].out, b.m[i].in_ = put(W), W.shape[0], W.shape[1]
lib.adapters_new(C.byref(b), rank, scale, 127)
for i, name in enumerate(NAMES):
    load(b.m[i].A, adapters[name][0].detach()); load(b.m[i].B, adapters[name][1].detach())
n = Batch(len(lens), rows, (L_ * len(lens))(*start), (L_ * len(lens))(*lens)); weights = lib.attention_room(cfg.num_attention_heads, float(sum(k * k for k in lens)))
t = lib.tape_new(C.byref(b), rows, weights, 256, float(cfg.rope_parameters["rope_theta"] if hasattr(cfg, "rope_parameters") else cfg.rope_theta), 1); T = t.contents
load(T.x, x); load(T.target, target); load(T.c, c)
lib.forward(C.byref(b), t, C.byref(n)); mine = get(T.y, rows, H); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); my_loss = (get(T.err, rows) * c).sum()
lib.backward(C.byref(b), t, C.byref(n))
far = lambda a, r: ((a - r).norm() / r.norm()).item()
print(folder.name, "block", L, "on", lib.ops_name().decode()); print(f"  output: relative error {far(mine, y.detach()):.1e}; loss {my_loss:.9f} against {loss.item():.9f}"); worst = far(mine, y.detach())
for i, name in enumerate(NAMES):
    A, B = adapters[name]; e = far(get(b.m[i].dA, *A.shape), A.grad), far(get(b.m[i].dB, *B.shape), B.grad); worst = max(worst, *e); print(f"  gradients of {name:17s} A {e[0]:.1e}  B {e[1]:.1e}")
for _ in range(3):
    lib.forward(C.byref(b), t, C.byref(n)); lib.finish(); s = time.perf_counter(); lib.forward(C.byref(b), t, C.byref(n)); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); lib.backward(C.byref(b), t, C.byref(n)); lib.finish(); s = time.perf_counter() - s
print(f"  there and back: {1000 * s:.1f} ms for {rows} tokens"); # many steps of Adam from the same start on the same data: the losses must stay together
lib.adam.argtypes = [P, P, P, P, C.c_size_t, F, C.c_int]; lib.zero.argtypes = [P, C.c_size_t]; lib.zero(b.mean, b.pars); lib.zero(b.square, b.pars)
opt = torch.optim.Adam([p for ab in adapters.values() for p in ab], lr=1e-3); pairs, STEPS, target = [], 40, y.detach() + 0.05 * target; load(T.target, target)
for s in range(STEPS):
    rate = 1e-3 * min(1, (s + 1) / 30) * (1 - .95 * s / STEPS)
    lib.forward(C.byref(b), t, C.byref(n)); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); mine = (get(T.err, rows) * c).sum().item(); lib.backward(C.byref(b), t, C.byref(n)); lib.adam(b.par, b.mean, b.square, b.grad, b.pars, rate, s + 1)
    out = []
    for z, k in zip(start, lens):
        a = torch.outer(torch.arange(k).double(), inv); a = torch.cat([a, a], -1)[None]; mask = torch.full((k, k), -torch.inf).double().triu(1)[None, None]; o = layer(x[None, z:z + k], attention_mask=mask, position_embeddings=(a.cos(), a.sin())); out.append((o[0] if isinstance(o, tuple) else o).reshape(k, H))
    loss = ((torch.cat(out) - target).square().mean(-1) * c).sum(); opt.zero_grad(); loss.backward(); [g.update(lr=rate) for g in opt.param_groups]; opt.step(); pairs.append((mine, loss.item()))
off = max(abs(a / r - 1) for a, r in pairs); drift = max(far(get(b.m[i].A, *adapters[name][0].shape), adapters[name][0].detach()) for i, name in enumerate(NAMES)); drift = max(drift, *(far(get(b.m[i].B, *adapters[name][1].shape), adapters[name][1].detach()) for i, name in enumerate(NAMES)))
print(f"  {STEPS} steps of Adam: loss {pairs[0][1]:.3e} -> {pairs[-1][1]:.3e}, largest relative difference {off:.1e}; adapters differ by {drift:.1e}")
ok = worst < 2e-5 and off < 1e-3 and drift < 1e-2; print("PASS" if ok else "FAIL", f"largest relative error of the block {worst:.1e}"); sys.exit(not ok)
