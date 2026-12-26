"""Blocks with experts, small and random, in the shapes of Qwen3-MoE and Granite-MoE: the C code against the transformers library and automatic derivatives in 64 bits. usage: experts_against_torch.py LIBRARY"""
import sys

import clib
from clib import *

lib = load_library(sys.argv[1]); print("experts on", lib.ops_name().decode()); bad = 0
H, heads, groups, d, U, E, k, rank, few, scale = 96, 6, 2, 16, 40, 12, 3, 8, 4, 2.0


class Mix(torch.nn.Module):
    """The mixture written out: shares by a softmax over the best scores, one small MLP per expert, adapters on each."""
    def __init__(s, R, W, ab):
        super().__init__(); s.R, s.W, s.ab = R, W, ab

    def forward(s, h):
        h = h.reshape(-1, H); v, i = (h @ s.R.T).topk(k, -1); p = v.softmax(-1); out = torch.zeros_like(h); s.seen = i
        f = lambda n, e, z: z @ s.W[n][e].T + scale * (z @ s.ab[n][0][e]) @ s.ab[n][1][e]
        for e in range(E):
            r, a = (i == e).nonzero(as_tuple=True)
            if len(r):
                out = out.index_add(0, r, p[r, a, None] * f(2, e, torch.nn.functional.silu(f(0, e, h[r])) * f(1, e, h[r])))
        return out[None]


for family in ("Qwen3-MoE", "Granite-MoE"):
    torch.manual_seed(5); common = dict(hidden_size=H, num_attention_heads=heads, num_key_value_heads=groups, num_experts_per_tok=k, num_hidden_layers=1, vocab_size=64, rms_norm_eps=1e-6)
    if family[0] == "Q":
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeConfig as Config, Qwen3MoeDecoderLayer as Layer
        cfg = Config(**common, head_dim=d, moe_intermediate_size=U, num_experts=E, norm_topk_prob=True, intermediate_size=2 * U); focus, branch = d ** -0.5, 1.0
    else:
        from transformers.models.granitemoe.modeling_granitemoe import GraniteMoeConfig as Config, GraniteMoeDecoderLayer as Layer
        cfg = Config(**common, intermediate_size=U, num_local_experts=E, attention_multiplier=0.09, residual_multiplier=0.22); focus, branch = 0.09, 0.22
    cfg._attn_implementation = "eager"; layer = Layer(cfg, 0).double().eval().requires_grad_(False)
    for p in layer.parameters():
        p.copy_(torch.randn_like(p) / math.sqrt(p.shape[-1]) if p.dim() > 1 else 0.5 + torch.rand_like(p))
    if family[0] == "Q":
        gu, down, R = layer.mlp.experts.gate_up_proj, layer.mlp.experts.down_proj, layer.mlp.gate.weight
    else:
        gu, down, R = layer.block_sparse_moe.input_linear.weight, layer.block_sparse_moe.output_linear.weight, layer.block_sparse_moe.router.layer.weight
    W = [gu[:, :U].clone(), gu[:, U:].clone(), down.clone()]
    dd = layer.self_attn.head_dim; lens = [23, 64, 1, 40]; start, n = batch(lens); rows = n.rows; theta = 10000.0
    x, target, c = torch.randn(rows, H).double() * 2, torch.randn(rows, H).double(), torch.rand(rows).double() / rows; plain = run(layer, x, start, lens, dd, theta)

    b = Block(width=H, units=U, heads=heads, groups=groups, d=dd, experts=E, active=k, eps=cfg.rms_norm_eps, focus=focus, branch=branch)
    b.norm1, b.norm2, b.router = put(layer.input_layernorm.weight), put(layer.post_attention_layernorm.weight), put(R)
    if family[0] == "Q":
        b.normq, b.normk = put(layer.self_attn.q_norm.weight), put(layer.self_attn.k_norm.weight)
    for i in range(4):
        w = layer.get_submodule(NAMES[i]).weight; b.m[i].W, b.m[i].out, b.m[i].in_ = put(w), w.shape[0], w.shape[1]
    for i, w in enumerate(W):
        b.m[4 + i].W, b.m[4 + i].out, b.m[4 + i].in_ = put(w), w.shape[1], w.shape[2]
    lib.adapters_new(C.byref(b), rank, few, scale, 127); lib.zero(b.par, b.pars)
    t = lib.tape_new(C.byref(b), rows, lib.attention_room(heads, float(sum(z * z for z in lens))), 128, theta, 1); T = t.contents; load(T.x, x); load(T.target, target); load(T.c, c)
    lib.forward(C.byref(b), t, C.byref(n)); e0 = far(get(T.y, rows, H), plain)

    ab = []                                                                    # adapters: four of the attention, then one set per expert
    for i in range(7):
        m, r, sets = b.m[i], (few if i >= 4 else rank), ((E,) if i >= 4 else ()); A = (torch.randn(*sets, m.in_, r).double() / math.sqrt(3 * r)).requires_grad_(); B = (torch.randn(*sets, r, m.out).double() * .05).requires_grad_(); ab.append((A, B)); load(m.A, A.detach()); load(m.B, B.detach())
    for i in range(4):
        m = layer.get_submodule(NAMES[i]); m.forward = lambda h, w=m.weight, A=ab[i][0], B=ab[i][1]: h @ w.T + scale * (h @ A) @ B
    mix = Mix(R.detach(), W, ab[4:]); setattr(layer, "mlp" if family[0] == "Q" else "block_sparse_moe", mix); y = run(layer, x, start, lens, dd, theta); loss = ((y - target).square().mean(-1) * c).sum(); loss.backward()
    lib.forward(C.byref(b), t, C.byref(n)); e1 = far(get(T.y, rows, H), y.detach()); lib.miss(T.dy, T.err, T.y, T.target, T.c, rows, H); lib.backward(C.byref(b), t, C.byref(n))
    errors = [max(far(get(getattr(b.m[i], "d" + z), *ab[i][j].shape), ab[i][j].grad) for j, z in enumerate("AB")) for i in range(7)]; idle = E - len(set(mix.seen.flatten().tolist())); same, said = with_brief(b, t, n, y.detach(), [(getattr(b.m[i], "d" + z), ab[i][j].grad) for i in range(7) for j, z in enumerate("AB")]); ok = max(e0, e1, *errors) < 2e-5 and same; bad += not ok
    print(f"  {family}: output like the library's to {e0:.1e}, with adapters to {e1:.1e}; gradients of q k v o gate up down to", " ".join(f"{z:.0e}" for z in errors), f"({idle} experts idle in the last text)", "PASS" if ok else "FAIL"); print("     " + said)
sys.exit(bad)
