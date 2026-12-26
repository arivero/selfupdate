"""The steps of --polar (polar.c) against the same rule written out in PyTorch with 64 bits, on a small random block. Both sides calculate their own gradients in every step.
usage: polar_against_torch.py LIBRARY        LIBRARY: libblock_cpu.so or libblock_cuda.so"""
import sys

from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaDecoderLayer as Layer

from clib import *

lib = load_library(sys.argv[1]); H, M, heads, groups, d, rank, scale, theta = 96, 320, 4, 2, 24, 12, 2.0, 10000.0; torch.manual_seed(1)
cfg = LlamaConfig(hidden_size=H, intermediate_size=M, num_attention_heads=heads, num_key_value_heads=groups, head_dim=d, num_hidden_layers=1, vocab_size=8); cfg._attn_implementation = "eager"
layer = Layer(cfg, 0).double().eval().requires_grad_(False)
for p in layer.parameters(): p.copy_(torch.randn_like(p) * (p.shape[-1] ** -0.5) if p.dim() > 1 else 1 + 0.1 * torch.randn_like(p))
layer.mlp.gate_proj.weight[: M // 2] -= 0.2                                     # many units that are mostly shut, as in real models
lens = [90, 150, 1, 88]; start, n = batch(lens); rows = n.rows; x = torch.randn(rows, H).double() * 2 + 0.7; target = torch.randn(rows, H).double(); c = torch.rand(rows).double() / rows
ours, inputs = {}, {}
for name in NAMES:
    m = layer.get_submodule(name); A = (torch.randn(m.in_features, rank).double() / math.sqrt(3 * rank)).requires_grad_(); B = (torch.randn(rank, m.out_features).double() * 1e-3).requires_grad_(); ours[name] = [A, B, torch.zeros_like(A), torch.zeros_like(B)]

    def forward(h, W=m.weight, A=A, B=B, name=name): inputs.setdefault(name, []).append(h.detach()); return h @ W.T + scale * (h @ A) @ B
    m.forward = forward
b = Block(width=H, units=M, heads=heads, groups=groups, d=d, eps=cfg.rms_norm_eps, focus=d ** -0.5, branch=1); b.norm1, b.norm2 = put(layer.input_layernorm.weight), put(layer.post_attention_layernorm.weight)
for i, name in enumerate(NAMES): W = layer.get_submodule(name).weight; b.m[i].W, b.m[i].out, b.m[i].in_ = put(W), W.shape[0], W.shape[1]
lib.adapters_new(C.byref(b), rank, 0, scale, 127)
for i, name in enumerate(NAMES): load(b.m[i].A, ours[name][0].detach()); load(b.m[i].B, ours[name][1].detach())
t = lib.tape_new(C.byref(b), rows, lib.attention_room(heads, float(sum(k * k for k in lens))), 256, theta, 1); T = t.contents; load(T.x, x); load(T.target, target); load(T.c, c)
V = C.c_void_p; lib.polar_new.restype = V; lib.polar_new.argtypes = [C.POINTER(Block), C.POINTER(Tape), C.POINTER(Batch), V, P]; lib.polar_step.argtypes = [V, C.c_double, C.c_double]; lib.polar_drop.argtypes = [V]


def gradients():
    y = run(layer, x, start, lens, d, theta); loss = ((y - target).square().mean(-1) * c).sum()
    for v in ours.values(): v[0].grad = v[1].grad = None
    loss.backward(); return loss.item()


def polar(D):                                                                   # D is long x rank
    s = D.norm(); D = D / s if s > 0 else D
    for _ in range(8): D = 1.5 * D - 0.5 * D @ (D.T @ D)
    return D


gradients(); keep = [(2 * j + 1) * rows // (2 * min(rows, 256)) for j in range(min(rows, 256))]; w = c[keep].sqrt()[:, None]; seen, frozen, first = {}, {}, {}
for name in NAMES: seen[name] = torch.cat([h.reshape(-1, h.shape[-1]) for h in inputs[name]])               # run() gives the texts to the layer one after the other
for name in NAMES:
    raw = seen[name][keep]; W = layer.get_submodule(name).weight; seen[name] = w * raw; frozen[name] = (seen[name] @ W.T).norm().item() / scale; first[name] = (seen[name] @ ours[name][0]).norm().item()
    if name.endswith("gate_proj"):
        g, u = raw @ W.T, raw @ layer.mlp.up_proj.weight.T; g.requires_grad_(); s = torch.nn.functional.silu(g) * u; slope = torch.autograd.grad(s.sum(), g)[0]; rms = lambda z: (w * z.detach()).square().sum().sqrt() / math.sqrt(w.square().sum() * M)
        share = min(1, (rms(s) / (rms(g) * rms(slope))).item()); frozen[name] *= share
lib.forward(C.byref(b), t, C.byref(n)); weights = np.ascontiguousarray(c, dtype=np.float32); p = lib.polar_new(C.byref(b), t, C.byref(n), None, weights.ctypes.data_as(P)); pairs = []
for step in range(8):
    h, decay = 0.03, 0.5; load(T.x, x)
    lib.forward(C.byref(b), t, C.byref(n)); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); mine = (get(T.err, rows) * c).sum().item(); lib.backward(C.byref(b), t, C.byref(n)); lib.polar_step(p, h, decay); pairs.append((mine, gradients()))
    with torch.no_grad():
        for name, (A, B, a, e) in ours.items():
            a.mul_(0.9).add_(0.1 * A.grad); e.mul_(0.9).add_(0.1 * B.grad); dA, dB = polar(0.1 * A.grad + 0.9 * a), polar((0.1 * B.grad + 0.9 * e).T).T; A.mul_(1 - decay * h); B.mul_(1 - decay * h); z, inn = seen[name], A.shape[0]
            B.sub_(h * min(frozen[name] / first[name], frozen[name] / (z @ A).norm().item()) * dB); q = z @ dA
            A.sub_(h * min(math.sqrt(inn / (3 * rank)), 4 * first[name] / q.norm().item(), frozen[name] / (q @ B).norm().item()) * dA)
off = max(abs(a / r - 1) for a, r in pairs); drift = max(max(far(get(getattr(b.m[i], k), *ours[name][j].shape), ours[name][j].detach()) for j, k in enumerate("AB")) for i, name in enumerate(NAMES)); lib.polar_drop(p)
print(f"8 polar steps on {lib.ops_name().decode()}, the gate's share is {share:.3f}: loss {pairs[0][1]:.3e} -> {pairs[-1][1]:.3e}, largest relative difference {off:.1e}; adapters differ by {drift:.1e}")
ok = off < 1e-4 and drift < 1e-2 and share < 1; print("PASS" if ok else "FAIL", "polar steps"); sys.exit(not ok)
