"""The first word of a text is hundreds of times as large as the others inside many models, and all others look at it. What does rounding to 4 bits do to it?

  first_word.py sizes MODEL ...                                  how large it becomes, layer by layer, and in how few places
  first_word.py harm MODEL LESSON TESTS CHATS                    ordinary text in the taught model, not rounded: is the harm spread over all words, or made by a few?
  first_word.py matrices MODEL LESSON PACK TESTS CHATS A-B       in each of the layers A to B: the rounding of which matrix moves ordinary text?
  first_word.py words MODEL LESSON PACK TESTS CHATS A-B          K and V rounded for the first word only, and for all the others only
  first_word.py rules MODEL LESSON PACK TESTS CHATS A-B LIBRARY  Q, K and V rounded with the four forms of the rule; LIBRARY: c/libload.so

MODEL is a folder in PAPER5_MODELS, LESSON a folder of adapters from c/sweep, PACK its file from --packed, TESTS data/eval/memory_tests_v2.jsonl, CHATS data/squad/chats_smollm2.txt.
Texts: 8 pieces of 128 tokens of prose, of Spanish and of chats. One layer is in memory at a time. PAPER5_DEVICE=cpu needs no card."""
import ctypes, gc, json, sys, types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper5_programs"))
from bigmem import *

K, N = 128, 8
where = lambda m: f"{'self_attn' if m[0] in 'qkvo' else 'mlp'}.{m}"


class Taught:
    """the taught matrices of a layer in full resolution, and those of the rounded model"""
    def __init__(self, net, lesson, pack=None):
        self.net, self.A, c = net, safe_open(lesson + "/adapter_model.safetensors", "pt", device=DEV), json.loads(Path(lesson, "adapter_config.json").read_text())
        self.scale, self.pack = c["lora_alpha"] / c["r"], open(pack, "rb") if pack else None
        self.shape = {m: tuple(net.tensor(f"model.layers.0.{where(m)}.weight").shape) for m in SEVEN}

    def full(self, L, l):
        a = lambda m, x: self.A.get_tensor(f"base_model.model.model.layers.{L}.{where(m)}.lora_{x}.weight").float()
        return {m: l.get_submodule(where(m)).weight.float() + self.scale * a(m, "B") @ a(m, "A") for m in SEVEN}

    def rounded(self, L):                               # 32 weights: 16 bytes with two numbers each; behind each matrix its 16-bit scales
        self.pack.seek(L * sum(a * b * 9 // 16 for a, b in self.shape.values())); out = {}
        for m, (a, b) in self.shape.items():
            q = np.frombuffer(self.pack.read(a * b // 2), np.uint8); step = np.frombuffer(self.pack.read(a * b // 16), np.float16).astype(np.float32); w = np.empty(a * b, np.float32)
            w[0::2], w[1::2] = (q & 15).astype(np.float32) - 8, (q >> 4).astype(np.float32) - 8
            out[m] = torch.from_numpy((w.reshape(-1, 32) * step[:, None]).reshape(a, b)).to(DEV)
        return out


def put(l, W):
    for m, w in W.items(): l.get_submodule(where(m)).weight = torch.nn.Parameter(w, requires_grad=False)


def texts(net, tests, chats):
    T = {}
    for line in open(tests, encoding="utf-8"):
        r = json.loads(line)
        if r["kind"] in ("prose", "Spanish"): T.setdefault(r["kind"], []).append(next(r[k] for k in ("text", "prompt", "passage") if k in r))
    X = {k: [x for x in (net.ids(t)[:K] for t in v) if len(x) == K][:N] for k, v in T.items()}
    c = net.ids(open(chats, encoding="utf-8").read()[:2_000_000]); s = len(c) // (N + 1) // K * K; X["chats"] = [c[i * s:i * s + K] for i in range(N)]
    return X, torch.tensor(sum(X.values(), []), device=DEV)


def apart(z, y):
    """per word: squared distance relative to the size of the untouched model's state; the first word stands aside"""
    return ((z - y).square().mean(-1) / torch.stack([floor(q) for q in y.square().mean(-1)]))[:, 1:]


def climb(net, X, upto, taught=None, rounded=True):
    """layer by layer: (number from 0, untouched layer, its input, its output, the taught model's input)"""
    h = F.embedding(X, net.embed()).float(); s = h.clone()
    for L in range(upto):
        gc.collect(); l = net.block(L); y = net.step(l, h); full = taught.full(L, l) if taught else None; small = taught.rounded(L) if taught and rounded else None
        yield L, l, h, y, s, full, small
        if taught: put(l, small if rounded else full); s = net.step(l, s)
        h = y


def sizes(*names):
    for name in names:
        net = Net(name); X = torch.tensor([[net.tok.convert_tokens_to_ids("<|im_start|>"), net.ids("user")[0]]], device=DEV); out = []
        for L, l, h, *_ in climb(net, X, net.n):
            q = l.input_layernorm(h)[0, 0].square(); q = (q / q.sum()).sort(descending=True); out.append(((h[0, 0].square().mean() / h[0, 1].square().mean()).item() ** .5, q.values[0].item(), q.indices[0].item()))
        big = max(out); k = out.index(big); print(f"{name}: times as large as the second word, at the input of each layer: " + " ".join(f"{x:.0f}" for x, _, _ in out)); print(f"  largest at layer {k + 1}; {100 * big[1]:.0f}% of the normed input is in place {big[2]} of {net.H}", flush=True)


def harm(name, lesson, tests, chats):
    net = Net(name); kinds, X = texts(net, tests, chats); print("layer | mean, median, 99th percentile, largest (thousandths), share of the worst 1%")
    s = None
    for L, l, h, y, s, full, _ in climb(net, X, net.n, Taught(net, lesson), rounded=False):
        put(l, full); e = apart(net.step(l, s), y); line = []
        for i, k in enumerate(kinds): v = e[i * N:(i + 1) * N].flatten().sort(descending=True).values; one = len(v) // 100; line.append(f"{k} {1000 * v.mean():.1f} {1000 * v.median():.1f} {1000 * v[one]:.0f} {1000 * v[0]:.0f} {100 * v[:one].sum() / v.sum():.0f}%")
        print(f"{L + 1:2d} | " + " | ".join(line), flush=True)


def layers(name, lesson, pack, tests, chats, span):
    net = Net(name); a, b = map(int, span.split("-")); _, X = texts(net, tests, chats)
    for step in climb(net, X, b, Taught(net, lesson, pack)):
        if step[0] + 1 >= a: yield net, *step


def matrices(*a):
    for net, L, l, h, y, s, full, small in layers(*a):
        out = []
        for what in ("", "q k v", "o", "gate up", "down", "q k v o gate up down"):
            put(l, {m: small[m] if m[:-5] in what.split() else full[m] for m in SEVEN}); out.append(f"{what or 'nothing'} {1000 * apart(net.step(l, s), y).mean():.1f}")
        print(f"layer {L + 1}, ordinary text moved (thousandths) with rounded: " + ", ".join(out), flush=True)


def words(*a):
    for net, L, l, h, y, s, full, small in layers(*a):
        out, x = [], net.block(L).input_layernorm(s)
        for m in ("k_proj", "v_proj"):
            for who in ("all", "the first", "the others"):
                k = net.block(L); put(k, full)
                def forward(self, x, big=full[m], thin=small[m], who=who):
                    o, r = F.linear(x, big), F.linear(x, thin)
                    return r if who == "all" else torch.cat([r[:, :1], o[:, 1:]], 1) if who == "the first" else torch.cat([o[:, :1], r[:, 1:]], 1)
                M = k.get_submodule(where(m)); M.forward = types.MethodType(forward, M); out.append(f"{m[0].upper()} for {who} {1000 * apart(net.step(k, s), y).mean():.1f}")
        put(l, full); print(f"layer {L + 1}, ordinary text moved (thousandths), nothing rounded {1000 * apart(net.step(l, s), y).mean():.1f}; rounded: " + ", ".join(out) + f"; the first word is {(s[:, 0].square().mean() / s[:, 1:].square().mean()).item() ** .5:.0f} times as large as the others", flush=True)


def rules(*a):
    lib = ctypes.CDLL(str(Path(a[-1]).resolve())); P, I = ctypes.c_void_p, ctypes.c_long; at = lambda x: x.ctypes.data
    lib.card.argtypes = lib.ram.argtypes = [I]; lib.card.restype = lib.ram.restype = P; lib.move.argtypes = [P, P, I]; lib.drop.argtypes = [P]; lib.cholesky.argtypes = [P, P, P, I, ctypes.c_double]
    lib.round_in_order.argtypes = [P, I, I, ctypes.c_int, P, P, P, P, P, P]; lib.order_groups.argtypes = [P, P, I]; lib.sums_in_order.argtypes = [P, P, P, I]
    for net, L, l, h, y, s, full, small in layers(*a[:-1]):
        H, x, own = net.H, l.input_layernorm(s), 1 / y.square().mean(-1); own = own / own[:, 1:].median(); r = x.flatten(0, 1).cpu(); first = torch.arange(len(r)) % K == 0
        kept = []; att = l.self_attn; put(l, full)                                    # how much is each word read? sum over the words that look at it: weight x share^2, mean over the heads
        pos = torch.arange(K, device=DEV)[None]; cos, sin = net.rot(x, pos); from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb as turn, repeat_kv
        q, k = (norm(p(x).view(len(x), K, -1, att.head_dim)).transpose(1, 2) for norm, p in ((att.q_norm, att.q_proj), (att.k_norm, att.k_proj))); q, k = turn(q, k, cos, sin)
        share = (q @ repeat_kv(k, att.num_key_value_groups).transpose(2, 3) * att.scaling).masked_fill(torch.ones(K, K, dtype=torch.bool, device=DEV).triu(1), -torch.inf).softmax(-1); read = (own[:, None, :, None] * share.square()).sum(2).mean(1)
        print(f"layer {L + 1}: relative error of the products of the first word / of the others, in percent; the first word is read like {read[:, 0].mean():.0f} words")
        for name, w, turned in (("own importance only", own, 0), ("with its readers", own + read, 0), ("largest inputs first", own, 1), ("both", own + read, 1)):
            S = ((r * w.flatten().cpu()[:, None]).T @ r).numpy().astype(np.float32); ridge = .3 * float(np.trace(S)) / H; order = np.arange(H // 32, dtype=np.int32); g, inverse, near = lib.card(H * H), lib.card(H * 256), lib.ram(H * 256); lib.move(g, at(S), H * H)
            if turned: use = np.diag(S).copy(); lib.order_groups(at(order), at(use), H); lib.sums_in_order(at(S), g, at(order), H); lib.move(g, at(S), H * H)
            assert lib.cholesky(g, inverse, near, H, ridge); out = []
            for m in ("k_proj", "v_proj", "q_proj"):
                W = full[m].cpu().numpy().copy(); lib.round_in_order(at(W), W.shape[0], H, 4, None, g, near, at(order), None, None); e, o = (torch.from_numpy(W) - full[m].cpu()) @ r.T, full[m].cpu() @ r.T
                out.append(m[0].upper() + " " + " / ".join(f"{100 * (e[:, i].square().sum() / o[:, i].square().sum()).item() ** .5:.1f}" for i in (first, ~first)))
            print(f"  {name:22s} " + "   ".join(out), flush=True); [lib.drop(p) for p in (g, inverse, near)]


if __name__ == "__main__": globals()[sys.argv[1]](*sys.argv[2:])
