"""One block of a real model: the C code's output, gradients and training steps against PyTorch's automatic ones in 64 bits.
usage: block_against_torch.py LIBRARY MODEL_FOLDER [BLOCK]        LIBRARY: libblock_cpu.so or libblock_cuda.so"""
import json, sys, time
from pathlib import Path

from safetensors import safe_open
from transformers import AutoConfig

import clib
from clib import *

lib, folder, L = load_library(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 7
cfg = AutoConfig.from_pretrained(folder); cfg._attn_implementation = "eager"; theta = float(cfg.rope_parameters["rope_theta"] if hasattr(cfg, "rope_parameters") else cfg.rope_theta)
if cfg.model_type == "qwen3":
    from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as Layer
elif cfg.model_type == "qwen2":
    from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer as Layer
else:
    from transformers.models.llama.modeling_llama import LlamaDecoderLayer as Layer
index = folder / "model.safetensors.index.json"; files = json.loads(index.read_text())["weight_map"] if index.exists() else None
pre = f"model.layers.{L}."; state = {}
for f in sorted(set(files.values())) if files else ["model.safetensors"]:
    with safe_open(folder / f, "pt") as h:
        state |= {k[len(pre):]: h.get_tensor(k).double() for k in h.keys() if k.startswith(pre)}
torch.manual_seed(0); layer = Layer(cfg, 0).double().eval().requires_grad_(False); layer.load_state_dict(state)
H, d = cfg.hidden_size, getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads; rank, scale = 16, 2.0
lens = [37, 150, 1, 88]; start, n = batch(lens); rows = n.rows
x, target, c = torch.randn(rows, H).double() * 3, torch.randn(rows, H).double(), torch.rand(rows).double() / rows

adapters = {}
for name in NAMES:
    m = layer.get_submodule(name); A = (torch.randn(m.in_features, rank).double() / math.sqrt(3 * rank)).requires_grad_(); B = (torch.randn(rank, m.out_features).double() * 0.01).requires_grad_(); adapters[name] = (A, B)
    m.forward = lambda h, W=m.weight, A=A, B=B, bias=m.bias: h @ W.T + scale * (h @ A) @ B + (0 if bias is None else bias)
y = run(layer, x, start, lens, d, theta); loss = ((y - target).square().mean(-1) * c).sum(); loss.backward()

b = Block(width=H, units=cfg.intermediate_size, heads=cfg.num_attention_heads, groups=cfg.num_key_value_heads, d=d, eps=cfg.rms_norm_eps, focus=d ** -0.5, branch=1)
b.norm1, b.norm2 = put(state["input_layernorm.weight"]), put(state["post_attention_layernorm.weight"])
if "self_attn.q_norm.weight" in state:
    b.normq, b.normk = put(state["self_attn.q_norm.weight"]), put(state["self_attn.k_norm.weight"])
for i, name in enumerate(NAMES[:3]):
    if name + ".bias" in state: b.bias[i] = put(state[name + ".bias"])
for i, name in enumerate(NAMES):
    W = state[name + ".weight"]; b.m[i].W, b.m[i].out, b.m[i].in_ = put(W), W.shape[0], W.shape[1]
lib.adapters_new(C.byref(b), rank, 0, scale, 127)
for i, name in enumerate(NAMES):
    load(b.m[i].A, adapters[name][0].detach()); load(b.m[i].B, adapters[name][1].detach())
t = lib.tape_new(C.byref(b), rows, lib.attention_room(b.heads, float(sum(k * k for k in lens))), 256, theta, 1); T = t.contents
load(T.x, x); load(T.target, target); load(T.c, c)
lib.forward(C.byref(b), t, C.byref(n)); mine = get(T.y, rows, H); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); my_loss = (get(T.err, rows) * c).sum()
lib.backward(C.byref(b), t, C.byref(n))
print(folder.name, "block", L, "on", lib.ops_name().decode()); worst = far(mine, y.detach()); print(f"  output: relative error {worst:.1e}; loss {my_loss:.9f} against {loss.item():.9f}")
for i, name in enumerate(NAMES):
    A, B = adapters[name]; e = far(get(b.m[i].dA, *A.shape), A.grad), far(get(b.m[i].dB, *B.shape), B.grad); worst = max(worst, *e); print(f"  gradients of {name:17s} A {e[0]:.1e}  B {e[1]:.1e}")
same, said = with_brief(b, t, n, y.detach(), [(getattr(b.m[i], "d" + k), adapters[name][j].grad) for i, name in enumerate(NAMES) for j, k in enumerate("AB")]); print("  " + said)
well, said = quick_steps(b, t, start, lens, x, target, c, [(getattr(b.m[i], "d" + k), adapters[name][j].grad) for i, name in enumerate(NAMES) for j, k in enumerate("AB")]); print("  " + said); same &= well
# the same with a bounded influence of single rows: some rows are far off, and the bound lies at the median error; the loss is Huber's then
wide = (y.detach() - target).square().mean(-1) * c; most = torch.full_like(wide, wide.median().item()); z = (run(layer, x, start, lens, d, theta) - target).square().mean(-1) * c; [p.grad.zero_() for pair in adapters.values() for p in pair]
torch.where(z > most, 2 * (z.clamp_min(1e-30) * most).sqrt() - most, z).sum().backward()
well, said = quick_steps(b, t, start, lens, x, target, c, [(getattr(b.m[i], "d" + k), adapters[name][j].grad) for i, name in enumerate(NAMES) for j, k in enumerate("AB")], most); print("  with a bounded influence, " + said); same &= well
for _ in range(3):
    lib.forward(C.byref(b), t, C.byref(n)); lib.finish(); s = time.perf_counter(); lib.forward(C.byref(b), t, C.byref(n)); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); lib.backward(C.byref(b), t, C.byref(n)); lib.finish(); s = time.perf_counter() - s
print(f"  there and back: {1000 * s:.1f} ms for {rows} tokens")

# many steps of Adam from the same start on the same data: the losses must stay together
opt = torch.optim.Adam([p for ab in adapters.values() for p in ab], lr=1e-3); pairs, STEPS, target = [], 40, y.detach() + 0.05 * target; load(T.target, target)
for s in range(STEPS):
    rate = 1e-3 * min(1, (s + 1) / 30) * (1 - .95 * s / STEPS)
    lib.forward(C.byref(b), t, C.byref(n)); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); mine = (get(T.err, rows) * c).sum().item(); lib.backward(C.byref(b), t, C.byref(n)); lib.adam(b.par, b.mean, b.square, b.grad, b.pars, rate, s + 1)
    loss = ((run(layer, x, start, lens, d, theta) - target).square().mean(-1) * c).sum(); opt.zero_grad(); loss.backward(); [g.update(lr=rate) for g in opt.param_groups]; opt.step(); pairs.append((mine, loss.item()))
off = max(abs(a / r - 1) for a, r in pairs); drift = max(max(far(get(getattr(b.m[i], k), *adapters[name][j].shape), adapters[name][j].detach()) for j, k in enumerate("AB")) for i, name in enumerate(NAMES))
print(f"  {STEPS} steps of Adam: loss {pairs[0][1]:.3e} -> {pairs[-1][1]:.3e}, largest relative difference {off:.1e}; adapters differ by {drift:.1e}")
# the matrices themselves learn, each one as soon as its gradient is there: after one step Adam's first average is a tenth of the gradient; then the same steps. Once more with brief factors: small changes of a
# matrix are lost in its brief form until they have added up, so the loss falls later, and in the end it is the same
lib.adapters_drop(C.byref(b)); lib.matrices_learn.argtypes = [C.POINTER(Block), C.POINTER(Tape), C.c_uint, C.c_int]; lib.matrices_done.argtypes = [C.POINTER(Block), C.POINTER(Tape)]; ends = []
for brief in (0, 1):
    W = {name: state[name + ".weight"].clone().requires_grad_() for name in NAMES}; opt = torch.optim.Adam(W.values(), lr=1e-4); pairs = []
    for i, name in enumerate(NAMES):
        load(b.m[i].W, state[name + ".weight"]); m = layer.get_submodule(name); m.forward = lambda h, W=W[name], bias=m.bias: h @ W.T + (0 if bias is None else bias)
    lib.matrices_learn(C.byref(b), t, 127, brief)
    for s in range(STEPS):
        T.rate, T.step = 1e-4 * min(1, (s + 1) / 30) * (1 - .95 * s / STEPS), s + 1
        lib.forward(C.byref(b), t, C.byref(n)); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); mine = (get(T.err, rows) * c).sum().item(); lib.backward(C.byref(b), t, C.byref(n))
        loss = ((run(layer, x, start, lens, d, theta) - target).square().mean(-1) * c).sum(); opt.zero_grad(); loss.backward(); pairs.append((mine, loss.item()))
        if not s: slope = max(far(10 * get(b.m[i].mean, *W[name].shape), W[name].grad) for i, name in enumerate(NAMES))
        [g.update(lr=T.rate) for g in opt.param_groups]; opt.step()
    lib.matrices_done(C.byref(b), t); off2 = max(abs(a / r - 1) for a, r in pairs); drift2 = max(far(get(b.m[i].W, *W[name].shape) - state[name + ".weight"], W[name].detach() - state[name + ".weight"]) for i, name in enumerate(NAMES))
    print(f"  whole matrices{', brief factors' if brief else ''}: gradients {slope:.1e}; {len(pairs)} steps of Adam: loss {pairs[0][1]:.3e} -> {pairs[-1][1]:.3e} and here {pairs[-1][0]:.3e}, largest relative difference {off2:.1e}; the changes differ by {drift2:.1e}")
    same &= (slope < 5e-2 and abs(pairs[-1][0] / pairs[-1][1] - 1) < 0.15 and drift2 < 0.3) if brief else (slope < 2e-5 and off2 < 2e-3 and drift2 < 1e-2)
ok = worst < 2e-5 and off < 2e-3 and drift < 1e-2 and same; print("PASS" if ok else "FAIL", f"largest relative error of the block {worst:.1e}"); sys.exit(not ok)
