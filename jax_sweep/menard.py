"""The method of ../c/sweep.c in JAX: texts are taught to a language model by heart, one transformer block at a time, with the model
as its own teacher. Only the way there is written here. JAX derives the way back, and its compiler XLA makes the kernels.

usage: menard.py MODEL_FOLDER LESSON OUTPUT_FOLDER STEPS BATCH RANK RATE WEIGHT FIRST LAST SEED [tf32|brief]
       LESSON comes from ../c/sweep ... --tokens-to LESSON. It throws the same dice as the programs in C and Fortran, so the
       adapters can be compared number by number. Models: Llama and Qwen3, without experts.

States are packed: the tokens of all texts of a batch stand one after the other in rows, and only attention looks at whole texts."""
import json, math, os, struct, sys, time
from functools import partial
from pathlib import Path

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")         # by default JAX takes three quarters of the card at once
# products by NVIDIA's library, and no trying out of variants: by default XLA makes kernels of its own for them and compiles for minutes
os.environ.setdefault("XLA_FLAGS", "--xla_gpu_enable_triton_gemm=false --xla_gpu_autotune_level=0")
import jax, jax.numpy as jnp, numpy as np
from jax.lax import Precision

PLACE = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
Q, K, V, O, GATE, UP, DOWN = range(7)
PER_STEP, WINDOW, SCALE, CLIMB = 8, 128, 2.0, 4096                      # pieces of ordinary text in a step, their tokens; tokens that climb at a time


# ---------------------------------------------------------------- the published files of a model, and the dice of the other programs
class Files:
    def __init__(self, folder):
        self.c = json.loads((Path(folder) / "config.json").read_text()); self.at = {}
        for f in sorted(Path(folder).glob("*.safetensors")):
            m = np.memmap(f, np.uint8, "r"); n = struct.unpack("<Q", m[:8].tobytes())[0]
            for name, t in json.loads(m[8:8 + n].tobytes()).items():
                if name != "__metadata__": self.at[name] = (m, 8 + n + t["data_offsets"][0], t["dtype"], t["shape"])

    def read(self, name, rows=slice(None), short=False):
        """A matrix as (out, in), or some of its rows: in 32 bits, or in bfloat16, the form in which most models are published."""
        m, at, dtype, shape = self.at[name]; x = np.frombuffer(m, dict(BF16=np.uint16, F16=np.float16, F32=np.float32)[dtype], math.prod(shape), at).reshape(shape)[rows]
        if dtype == "BF16" and short: return jnp.asarray(x).view(jnp.bfloat16)
        x = (x.astype(np.uint32) << 16).view(np.float32) if dtype == "BF16" else x.astype(np.float32); return jnp.asarray(x).astype(jnp.bfloat16) if short else jnp.asarray(x)


class Dice:                                                             # xoshiro256**
    M = 2**64 - 1

    def __init__(self, seed):
        s, self.s = seed & self.M, []
        for _ in range(4):
            s = (s + 0x9E3779B97F4A7C15) & self.M; z = s; z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & self.M; z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & self.M; self.s.append(z ^ (z >> 31))

    def throw(self):
        a, b, c, d = self.s; M = self.M; r = (b * 5) & M; r = (((r << 7) | (r >> 57)) & M) * 9 & M; t = (b << 17) & M
        c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; self.s = [a, b, c, ((d << 45) | (d >> 19)) & M]; return r

    def below(self, n): return self.throw() % n

    def normals(self, n):
        r = [self.throw() for _ in range(2 * n)]; u = (np.array([x >> 11 for x in r[::2]], np.float64) + 1) * 2.0**-53; v = np.array([x >> 11 for x in r[1::2]], np.float64) * 2.0**-53
        return np.sqrt(-2 * np.log(u)) * np.cos(2 * np.pi * v)


# ---------------------------------------------------------------- the block
@jax.custom_vjp
def brief(x, S):                                                        # a product with W in bfloat16, sums in 32 bits; the same on the way back
    return jnp.matmul(x.astype(jnp.bfloat16), S.T, preferred_element_type=jnp.float32)
brief.defvjp(lambda x, S: (brief(x, S), S), lambda S, dy: (jnp.matmul(dy.astype(jnp.bfloat16), S, preferred_element_type=jnp.float32), None))


def norm(x, w, eps): return w * x / jnp.sqrt(jnp.mean(x * x, -1, keepdims=True) + eps)


def turn(x, cs):                                                        # rotary positions: x (tokens, heads, d)
    p, q = jnp.split(x, 2, -1); c, s = jnp.split(cs[:, None], 2, -1); return jnp.concatenate([p * c - q * s, q * c + p * s], -1)


def forward(shape, way, b, ad, x, cs, idx, who, pos):
    """x (tokens, wide) through the block. idx (texts, T): the row of each token of each text, any row where a text has ended; who and pos: text and
    place of each row. ad: the adapters (A, B) of all matrices, or None. way: exact, tf32 or brief, for the products."""
    heads, groups, d, eps = shape; n = len(x); P = Precision.HIGHEST if way == "exact" else Precision.HIGH          # HIGH is TF32 on a card

    def linear(i, x):
        y = brief(x, b["S"][i]) if way == "brief" else jnp.matmul(x, b["W"][i].T, precision=P)
        return y if ad is None else y + SCALE * jnp.matmul(jnp.matmul(x, ad[i][0], precision=P), ad[i][1], precision=P)

    a = norm(x, b["norm1"], eps); q, k, v = linear(Q, a).reshape(n, heads, d), linear(K, a).reshape(n, groups, d), linear(V, a).reshape(n, groups, d)
    if "normq" in b: q, k = norm(q, b["normq"], eps), norm(k, b["normk"], eps)
    q, k = turn(q, cs[pos]), turn(k, cs[pos]); T = idx.shape[1]; q = q[idx].reshape(*idx.shape, groups, heads // groups, d)
    s = jnp.einsum("tjgsd,tkgd->tgsjk", q, k[idx], precision=P) / math.sqrt(d); p = jax.nn.softmax(jnp.where(jnp.tril(jnp.ones((T, T), bool)), s, -jnp.inf), -1)
    z = jnp.einsum("tgsjk,tkgd->tjgsd", p, v[idx], precision=P)[who, pos].reshape(n, heads * d)
    mid = x + linear(O, z); h = norm(mid, b["norm2"], eps)
    return mid + linear(DOWN, jax.nn.silu(linear(GATE, h)) * linear(UP, h))


@partial(jax.jit, static_argnums=(0, 1), donate_argnums=(3, 4, 5))
def step(shape, way, b, ad, m, v, X, G, cs, src, c, idx, who, pos, rate, k):
    """One step of Adam on the rows `src` of the states X, which shall become G; c: how much each row counts."""
    def loss(ad): return jnp.sum(c * jnp.mean((forward(shape, way, b, ad, X[src], cs, idx, who, pos) - G[src])**2, -1))
    g = jax.grad(loss)(ad); m = jax.tree.map(lambda m, g: 0.9 * m + 0.1 * g, m, g); v = jax.tree.map(lambda v, g: 0.999 * v + 0.001 * g * g, v, g)
    return jax.tree.map(lambda p, m, v: p - rate / (1 - 0.9**k) * m / (jnp.sqrt(v) / jnp.sqrt(1 - 0.999**k) + 1e-8), ad, m, v), m, v


climb_some = jax.jit(forward, static_argnums=(0, 1))
sizes = jax.jit(lambda a, b=0.0: jnp.mean((a - b)**2, -1))


# ---------------------------------------------------------------- texts on their way through the blocks
def seats(lens, n, T):
    """Where the tokens of a batch sit: idx, who and pos of forward(), for n rows of which the last ones may stay empty."""
    idx = np.zeros((len(lens), T), np.int32); who = np.zeros(n, np.int32); pos = np.zeros(n, np.int32); at = 0
    for t, l in enumerate(lens): idx[t, :l] = np.arange(at, at + l); who[at:at + l] = t; pos[at:at + l] = np.arange(l); at += l
    return idx, who, pos


up = lambda n, k: -(-n // k) * k                                        # to the next multiple of k: XLA compiles once for each shape
starts = lambda lens: np.concatenate([[0], np.cumsum(lens)])[:-1]


class Sweep:
    def __init__(self, folder):
        self.f = Files(folder); c = self.f.c; self.H = c["hidden_size"]; heads = c["num_attention_heads"]; d = c.get("head_dim") or self.H // heads; self.layers = c["num_hidden_layers"]
        self.shape = (heads, c.get("num_key_value_heads", heads), d, c.get("rms_norm_eps", 1e-6)); theta = c.get("rope_theta") or c["rope_parameters"]["rope_theta"]
        a = np.arange(4096)[:, None] / theta**(np.arange(d // 2) / (d // 2)); self.cs = jnp.asarray(np.concatenate([np.cos(a), np.sin(a)], 1), jnp.float32)

    def block(self, L, short):
        r = lambda s, **k: self.f.read(f"model.layers.{L}.{s}.weight", **k); b = dict(W=[r(p) for p in PLACE], norm1=r("input_layernorm"), norm2=r("post_attention_layernorm"))
        if short: b["S"] = [r(p, short=True) for p in PLACE]
        if f"model.layers.{L}.self_attn.q_norm.weight" in self.f.at: b |= dict(normq=r("self_attn.q_norm"), normk=r("self_attn.k_norm"))
        return b

    def climb(self, b, ad, h, lens):
        out, i, at = [], 0, 0
        while i < len(lens):
            j, n = i, 0
            while j < len(lens) and (j == i or n + lens[j] <= CLIMB): n += lens[j]; j += 1
            m, T = up(n, 512), up(max(lens[i:j]), 64); idx, who, pos = seats(lens[i:j], m, T); x = h[at:at + n]; x = jnp.pad(x, ((0, m - n), (0, 0))) if m > n else x
            out.append(climb_some(self.shape, "exact", {k: v for k, v in b.items() if k != "S"}, ad, x, self.cs, idx, who, pos)[:n]); i, at = j, at + n
        return jnp.concatenate(out)

    def teach(self, b, way, X, G, count, lens, texts, seed, steps, batch, rank, rate, weight):
        """`steps` steps on batches of the first `texts` texts and of the pieces of ordinary text behind them."""
        dice = Dice(seed); each = min(batch, texts); at = starts(lens); plain = len(lens) - texts; T = up(max(lens), 8)
        ad = [[jnp.asarray((dice.normals(w.shape[1] * rank) / math.sqrt(3.0 * rank)).reshape(-1, rank), jnp.float32), jnp.zeros((rank, w.shape[0]))] for w in b["W"]]; m, v = (jax.tree.map(jnp.zeros_like, ad) for _ in range(2)); order, left = list(range(texts)), 0

        def draw():                                                     # the texts of the next step
            nonlocal left
            if left < each:
                left = texts
                for i in range(texts - 1, 0, -1): j = dice.below(i + 1); order[i], order[j] = order[j], order[i]
            some = [order[left - 1 - i] for i in range(each)]; left -= each; return some + [texts + dice.below(plain) for _ in range(PER_STEP if plain else 0)]

        def ready(some):                                                # and what the card has to know about them
            l = [lens[i] for i in some]; n = sum(l); N = up(n, 128); src, c = np.zeros(N, np.int32), np.zeros(N, np.float32); src[:n] = np.concatenate([np.arange(at[i], at[i] + lens[i]) for i in some]); first = sum(l[:each]); c[:n] = count[src[:n]]
            c[:first] /= first; c[first:n] *= weight / max(n - first, 1); return src, c, *seats(l, N, T)

        state = dice.s, list(order), left; shapes = {up(sum(lens[i] for i in draw()), 128) for _ in range(1000)}; dice.s, order[:], left = state         # shapes that will come up
        t = time.time(); known = {N: step.lower(self.shape, way, b, ad, m, v, X, G, self.cs, *(jax.ShapeDtypeStruct(s, k) for s, k in (((N,), np.int32), ((N,), np.float32), ((each + PER_STEP * bool(plain), T), np.int32), ((N,), np.int32), ((N,), np.int32))), np.float32(0), np.float32(1)).compile() for N in sorted(shapes)}
        self.compiling = f"{len(known)} shapes compiled in {time.time() - t:.3f} s"; t = time.time()
        for s in range(1, steps + 1):
            a = ready(draw()); ad, m, v = known[len(a[0])](b, ad, m, v, X, G, self.cs, *a, np.float32(rate * min(s / 30, 1) * (1 - 0.95 * (s - 1) / steps)), np.float32(s))
        jax.block_until_ready(ad); self.compiling += f", {(time.time() - t) / steps * 1000:.1f} ms a step"; return ad


def importance(h): s = np.asarray(sizes(h)); return 1 / np.maximum(s, max(1e-3 * np.sort(s)[(len(s) - 1) // 2], 1e-12))


def main(model, lesson, out, steps, batch, rank, rate, weight, first, last, seed, way="exact"):
    steps, batch, rank, first, last, seed, rate, weight = *map(int, (steps, batch, rank, first, last, seed)), float(rate), float(weight); z = Sweep(model); last = min(last, z.layers)
    L = Path(lesson).read_text().split("\n"); N, plain = map(int, L[0].split()); item = [(np.array(L[2 + 3 * i].split(), int), np.array(L[3 + 3 * i].split(), int), int(L[1 + 3 * i].split()[2])) for i in range(N)]; rest = np.array(" ".join(L[1 + 3 * N:]).split(), int)
    E = "model.embed_tokens.weight"; first_states = lambda ids: z.f.read(E, ids); long, lens, wins = [len(t) for t, _, _ in item], [len(s) for _, s, _ in item], [WINDOW] * plain; seen = np.concatenate([a + s for a, (_, s, _) in zip(starts(long), item)])
    teacher, student, keep = first_states(np.concatenate([t for t, _, _ in item])), first_states(np.concatenate([t[s] for t, s, _ in item])), first_states(rest); kept, learned = keep, {}
    print(f"{N} texts; ordinary text: {plain} windows; {last - first + 1} blocks; {jax.devices()[0].device_kind}, JAX {jax.__version__}", flush=True); of = np.repeat(1 / np.array(lens) / N, lens)
    for l in range(1, z.layers + 1):
        t = time.time(); taught = first <= l <= last; b = z.block(l - 1, way == "brief" and taught); teacher, keep, before = z.climb(b, None, teacher, long), z.climb(b, None, keep, wins), keep; target = teacher[seen]; w, wk = importance(target), importance(keep)
        if l == first: kept = before
        error = lambda h: float(np.sum(np.asarray(sizes(h, target)) * w * of)); missing = error(z.climb(b, None, student, lens)); ad = None
        if taught: ad = learned[l] = z.teach(b, way, jnp.concatenate([student, kept]), jnp.concatenate([target, keep]), np.concatenate([w, wk]), lens + wins, N, seed * 1000003 + l - 1, steps, batch, rank, rate, weight)
        student = z.climb(b, ad, student, lens); kept = z.climb(b, ad, kept, wins) if l >= first else keep
        print(f"block {l:2d} of {z.layers}: error left {error(student):.5f} of {missing:.4f}, ordinary text moved {float(np.mean(np.asarray(sizes(kept, keep)) * wk)):.5f}, {time.time() - t:.1f} s" + (f"  ({z.compiling})" if taught else ""), flush=True)
    head = z.f.read("lm_head.weight" if "lm_head.weight" in z.f.at else E); h = norm(student, z.f.read("model.norm.weight"), z.shape[3]); right = []
    for a, (t, s, k) in zip(starts(lens), item): right.append(np.asarray(jnp.argmax(h[a + k - 1:a + len(s) - 1] @ head.T, -1)) == t[s[k:]])
    print(f"the student recites {sum(r.all() for r in right)} of {N} texts word for word ({100 * np.concatenate(right).mean():.2f}% of the tokens)"); write(Path(out), learned, rank); print("adapters:", out)


def write(out, learned, rank):
    """The file of the PEFT library, which ../c/say and Python read too."""
    from safetensors.numpy import save_file
    out.mkdir(parents=True, exist_ok=True); save_file({f"base_model.model.model.layers.{l - 1}.{PLACE[i]}.lora_{s}.weight": np.ascontiguousarray(np.asarray(x).T) for l, ad in learned.items() for i, pair in enumerate(ad) for s, x in zip("AB", pair)}, out / "adapter_model.safetensors", metadata=dict(format="pt"))
    (out / "adapter_config.json").write_text(json.dumps(dict(peft_type="LORA", task_type="CAUSAL_LM", r=rank, lora_alpha=int(SCALE * rank), lora_dropout=0.0, bias="none", target_modules=[p.split(".")[1] for p in PLACE], layers_to_transform=[l - 1 for l in learned])))


if __name__ == "__main__":
    if len(sys.argv) not in (12, 13) or len(sys.argv) == 13 and sys.argv[12] not in ("exact", "tf32", "brief"): sys.exit(__doc__)
    main(*sys.argv[1:])
