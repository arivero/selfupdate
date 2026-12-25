"""Memories in larger models on one 12 GB card: the equation of paper 4 for any Qwen3 or SmolLM2 model.

One ridge regression per block changes the matrix that writes the MLP's output, so that every token the student sees ends up in the teacher's state. Blocks are solved from the bottom up and read what the solved blocks below them really produce (v5's input rule). No gradient, no logit and no reference text enters.

What differs from ../paper4_programs/mem.py:
* The weights stay in the 16 bits of the model file and every product is computed in 32 bits. The arithmetic is that of paper 4 and the memory is half.
* One block of the model is on the card at a time. The teacher and any number of students climb together (jobs with different amounts of text, ranks, or weights of ordinary text), so the teacher is computed once.
* The normal equations are summed in 32 bits, factorized in 64 bits, and the solution is refined with conjugate gradients on the rows themselves. `--check` in validate.py compares this with a solution in 64 bits throughout.
"""
import json, math, os, time, types
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get("PAPER5_WORK", "work"))
MODELS = Path(os.environ.get("PAPER5_MODELS", "models"))
DEV = os.environ.get("PAPER5_DEVICE", "cuda")
SYSTEM = "You are a helpful assistant."
SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
torch.set_grad_enabled(False)


# ---------------------------------------------------------------- arithmetic: 16-bit weights, 32-bit products
def _linear(self, x):
    return F.linear(x, self.weight.float(), None if self.bias is None else self.bias.float())


def patch(module):
    """Every Linear below ``module`` computes in 32 bits; small vectors (norms) are stored in 32 bits."""
    for m in module.modules():
        if isinstance(m, torch.nn.Linear):
            m.forward = types.MethodType(_linear, m)
        else:
            for p in m.parameters(recurse=False):
                if p.dim() < 2:
                    p.data = p.data.float()
    return module


# ---------------------------------------------------------------- a model read block by block from its file
class Net:
    def __init__(self, name):
        self.name, self.path = name, MODELS / name
        self.tok = AutoTokenizer.from_pretrained(self.path)
        self.cfg = AutoConfig.from_pretrained(self.path)
        self.cfg._attn_implementation = "sdpa"
        self.end = self.tok.convert_tokens_to_ids("<|im_end|>")
        index = self.path / "model.safetensors.index.json"
        files = json.loads(index.read_text())["weight_map"] if index.exists() else None
        if files is None:
            with safe_open(self.path / "model.safetensors", "pt") as f:
                files = {k: "model.safetensors" for k in f.keys()}
        self.files, self.open = files, {}
        if self.cfg.model_type == "qwen3":
            from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer as Layer, Qwen3RotaryEmbedding as Rot
        elif self.cfg.model_type == "llama":
            from transformers.models.llama.modeling_llama import LlamaDecoderLayer as Layer, LlamaRotaryEmbedding as Rot
        else:
            raise NotImplementedError(self.cfg.model_type)
        self.Layer, self.rot = Layer, Rot(self.cfg).to(DEV)
        self.n, self.H, self.M = self.cfg.num_hidden_layers, self.cfg.hidden_size, self.cfg.intermediate_size
        self.think = "<think>\n\n</think>\n\n" if self.cfg.model_type == "qwen3" else ""     # Qwen3's own form of an answer without thinking

    def tensor(self, name, device=DEV):
        f = self.files[name]
        if f not in self.open:
            self.open[f] = safe_open(self.path / f, "pt", device=device)
        return self.open[f].get_tensor(name)

    def block(self, L):
        with torch.device("meta"):
            l = self.Layer(self.cfg, 0)
        p = f"model.layers.{L}."
        l.load_state_dict({k[len(p):]: self.tensor(k) for k in self.files if k.startswith(p)}, assign=True)
        l = patch(l.eval().requires_grad_(False))
        l.keys = None
        down = l.mlp.down_proj

        def forward(self_, x):
            if l.keys is not None:
                l.keys.append(x)
            return _linear(self_, x)
        down.forward = types.MethodType(forward, down)
        return l

    def step(self, l, h, keyed=False):
        """One block on right-padded sequences; ``keyed`` also returns the activations of the MLP units."""
        pos = torch.arange(h.shape[1], device=h.device)[None]
        l.keys = [] if keyed else None
        o = l(h, attention_mask=None, position_ids=pos, position_embeddings=self.rot(h, pos))
        o = o[0] if isinstance(o, tuple) else o
        k, l.keys = (l.keys[0] if keyed else None), None
        return (k, o) if keyed else o

    # ---- prompts: the same turns for every model
    def ids(self, s):
        return self.tok(s, add_special_tokens=False).input_ids

    @property
    def head(self):
        return f"<|im_start|>system\n{SYSTEM}"

    def ask(self, q):
        return f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{self.think}"

    def shown(self, key, text, k=3, name="Text"):
        """The teacher has the text in its system turn and k finished recitations before the last request; the student has the last request only.
        Returns the teacher's ids, the rows that the student sees, and where the answer starts in the student's ids."""
        a, q, x = self.ids(self.head), self.ids(self.ask(key)), self.ids(text)
        ctx = self.ids(f"\n\n{name}:\n{text}") + (q + x) * k
        full = a + ctx + q + x + [self.end]
        return full, list(range(len(a))) + list(range(len(a) + len(ctx), len(full))), len(a) + len(q)

    def embed(self):
        return self.tensor("model.embed_tokens.weight")

    def head_weight(self):
        return self.tensor("lm_head.weight") if "lm_head.weight" in self.files and not self.cfg.tie_word_embeddings else self.embed()

    def final_norm(self, h):
        w = self.tensor("model.norm.weight").float()
        return h * torch.rsqrt(h.square().mean(-1, keepdim=True) + self.cfg.rms_norm_eps) * w


def logits(h, W, chunk=32768):
    return torch.cat([h @ w.float().T for w in W.split(chunk)], -1)


def batches(lens, budget):
    order, out = sorted(range(len(lens)), key=lambda i: lens[i]), [[]]
    for i in order:
        if out[-1] and (len(out[-1]) + 1) * lens[i] > budget:
            out.append([])
        out[-1].append(i)
    return out


def floor(q):
    return q.clamp_min(1e-3 * q.median()).clamp_min(1e-12)


def size(x):
    return floor(x.square().mean(-1))


# ---------------------------------------------------------------- the ridge equation
def ridge(rows, lam, iters=20, tol=1e-7):
    """argmin |q D - c|^2 + lam' |D|^2 with lam' = lam * mean diagonal of q'q; ``rows`` is a list of (q, c) in 32 bits, already weighted."""
    M, H = rows[0][0].shape[1], rows[0][1].shape[1]
    G = torch.zeros(M, M, dtype=torch.double, device=DEV)
    X = torch.zeros(M, H, dtype=torch.double, device=DEV)
    for q, c in rows:
        for a, b in zip(q.split(4096), c.split(4096)):
            G += a.T @ a
            X += a.T @ b
    lam_ = lam * G.diagonal().mean().item()
    G.diagonal().add_(lam_)
    bump = 0.0
    while True:
        C, bad = torch.linalg.cholesky_ex(G)
        if not bad:
            break
        bump = max(10 * bump, lam_)
        G.diagonal().add_(bump)
    del G
    C = C.float()
    solve = lambda R: torch.cholesky_solve(R, C)

    def apply(D):                              # (q'q + lam') D
        out = lam_ * D
        for q, _ in rows:
            for a in q.split(16384):
                out = out + a.T @ (a @ D)
        return out
    D = solve(X.float())
    R = -lam_ * D                              # residual of the normal equations, from the rows themselves
    for q, c in rows:
        for a, b in zip(q.split(16384), c.split(16384)):
            R = R + a.T @ (b - a @ D)
    norm0 = X.float().norm(dim=0).clamp_min(1e-30)
    del X
    Z = solve(R); P = Z.clone(); rz = (R * Z).sum(0); used = 0
    for used in range(1, iters + 1):
        if (R.norm(dim=0) / norm0).max() < tol:
            break
        Q = apply(P)
        a = rz / (P * Q).sum(0).clamp_min(1e-38)
        D += a * P; R -= a * Q
        Z = solve(R); new = (R * Z).sum(0)
        P = Z + (new / rz.clamp_min(1e-38)) * P; rz = new
    return D, lam_, used, (R.norm(dim=0) / norm0).max().item()


def truncate(rows, D, lam_, rank):
    """The best map of this rank in the metric of the same equation (reduced-rank regression): D ~ U V."""
    H = D.shape[1]
    if rank is None or rank >= H:
        return D, None
    B = lam_ * (D.T @ D).double()
    for q, _ in rows:
        for a in q.split(16384):
            p = a @ D
            B += p.T @ p
    V = leading(B, rank).float()
    return D @ V, V.T.contiguous()


def leading(B, r):
    """The r leading eigenvectors of a symmetric matrix: subspace iteration on the card in 64 bits, or the full decomposition if r is not small."""
    n = B.shape[0]; k = r + 64
    if k > n // 2:
        return torch.linalg.eigh(B.cpu())[1][:, -r:].to(B.device)
    g = torch.Generator(B.device).manual_seed(0); Q = torch.linalg.qr(B @ torch.randn(n, k, dtype=B.dtype, device=B.device, generator=g))[0]
    for _ in range(8):
        Q = torch.linalg.qr(B @ Q)[0]
    return Q @ torch.linalg.eigh(Q.T @ B @ Q)[1][:, -r:]


def add(o, k, mem):
    U, V = mem
    return o + (k @ U if V is None else (k @ U) @ V)


# ---------------------------------------------------------------- teacher and students climb together
def pad(X, fill):
    n = max(map(len, X))
    return torch.tensor([x + [fill] * (n - len(x)) for x in X], device=DEV)


class Student:
    """One memory in the making. ``use``: numbers of the items it is taught. ``mu``: weight of all ordinary text together against all taught rows."""
    def __init__(self, net, name, items, use, rank=None, mu=0.0, lam=1e-5, inputs="own", budget=None, windows=None, active=None):
        budget = budget or max(3072, min(8192, int(8192 * 6.3e6 / (net.H * net.M))))
        self.active = active                   # blocks that get an equation (default all)
        self.name, self.use, self.rank, self.mu, self.lam, self.inputs = name, list(use), rank, mu, lam, inputs
        self.B = [[self.use[j] for j in b] for b in batches([len(items[i][1]) for i in self.use], budget)]
        self.rows = sum(len(items[i][1]) for i in self.use)
        self.windows, self.mem, self.left, self.ordinary, self.S, self.P = windows, [], [], [], None, None

    def start(self, net, items, E, off):
        self.S, self.mask, self.at = [], [], []; self.wait = "cpu" if net.H * net.M > 1e7 else DEV      # large models: states wait in main memory while others are worked on
        for b in self.B:
            seen = [[items[i][0][j] for j in items[i][1]] for i in b]
            self.S.append(F.embedding(pad(seen, net.end), E).float().to(self.wait))
            n = self.S[-1].shape[1]
            self.mask.append(torch.tensor([[True] * len(s) + [False] * (n - len(s)) for s in seen], device=DEV))
            self.at.append(torch.cat([torch.arange(off[i], off[i] + len(s), device=DEV) for i, s in zip(b, seen)]))
        if self.mu > 0:
            self.P = [F.embedding(w, E).float().to(self.wait) for w in self.windows.to(DEV).split(32)]

    def solve(self, net, L, l, want, before, free, keep=True):
        self.S = [h.to(DEV) for h in self.S]; out = self._solve(net, L, l, want, before, free, keep); self.S = [h.to(self.wait) for h in self.S]; return out

    def _solve(self, net, L, l, want, before, free, keep):
        """The equation of this block. ``want``: teacher's rows after the block, ``before``: before it (v4.6's rule), ``free``: ordinary text in the untouched model."""
        if self.active is not None and L not in self.active:                   # this block stays as it is
            self.S = [net.step(l, h) for h in self.S]; self.P = [net.step(l, h.to(DEV)).to(self.wait) for h in self.P] if self.P is not None else None
            self.left.append(float("nan")); self.mem.append({}); return 0, 0.0
        real = None
        if self.inputs == "teacher" and before is not None:                    # the equation reads the teacher's states; the assembled model is followed beside it
            real = self.S; self.S = [h.clone() for h in real]
            for h, m, at in zip(self.S, self.mask, self.at):
                h[m] = before[at]
        lo = 1e-3 * torch.cat([want[at].square().mean(-1) for at in self.at]).median()          # one floor for all batches
        w = [1 / want[at].square().mean(-1).clamp_min(lo).clamp_min(1e-12) for at in self.at]
        n = self.windows.numel() if self.P is not None else 0
        rows, outs, roots = [], [], []
        for h, m, at, r in zip(self.S, self.mask, self.at, w):
            k, o = net.step(l, h, True); q = r.sqrt()[:, None]
            rows.append((k[m] * q, (want[at] - o[m]) * q)); outs.append(o); roots.append(q)
        if real is None:
            self.S = [None] * len(self.S); h = None
        for h, f in zip(self.P or [], free or []):
            k, o = net.step(l, h.to(DEV), True); q = (self.mu * self.rows / n / size(f)).sqrt()[..., None]
            rows.append(((k * q).flatten(0, 1), ((f - o) * q).flatten(0, 1))); outs.append(o); roots.append(q)
        k = o = None
        D, lam_, used, res = ridge(rows, self.lam)
        mem = truncate(rows, D, lam_, self.rank); del D
        change = lambda q: q @ mem[0] if mem[1] is None else (q @ mem[0]) @ mem[1]
        err = 0.0
        for j, (m, r) in enumerate(zip(self.mask, w)):                          # the rows were weighted, so the change is too
            c = change(rows[j][0]); err += (rows[j][1] - c).square().mean(-1).sum(); outs[j][m] += c / roots[j]
        self.left.append((err / self.rows).item())
        nS = len(self.S)
        self.S = outs[:nS] if real is None else [(lambda k, o: add(o, k, mem))(*net.step(l, h, True)) for h in real]
        if real is not None:
            self.left[-1] = (sum(((s[m] - want[at]).square().mean(-1) * r).sum() for s, m, at, r in zip(self.S, self.mask, self.at, w)) / self.rows).item()
        if self.P is not None:
            far = []
            for j, f in enumerate(free):
                p = outs[nS + j]; p += (change(rows[nS + j][0]) / roots[nS + j].flatten(0, 1)).view_as(p); far.append(((p - f).square().mean(-1) / size(f)).mean().item()); self.P[j] = p.to(self.wait)
            self.ordinary.append(sum(far) / len(far))
        del rows, outs
        if keep:
            self.mem.append(tuple(None if x is None else x.cpu() for x in mem))
        return used, res


def climb(net, items, students, budget=16384, log=print, keep=True, every=7, teacher_on=()):
    """Teach all students in one pass over the model file. Returns, for every item of the teacher and of each student, whether each token of the answer is the first choice.
    ``teacher_on``: further items for the teacher alone (with no students this only tests the teacher)."""
    torch.cuda.reset_peak_memory_stats(); t0 = time.time(); budget = max(4096, min(budget, int(budget * 6.3e6 / (net.H * net.M))))      # smaller batches for larger models
    E = net.embed(); used = sorted({i for s in students for i in s.use} | set(teacher_on))
    TB = [[used[j] for j in b] for b in batches([len(items[i][0]) for i in used], budget)]
    off, n = {}, 0
    for i in used:
        off[i] = n; n += len(items[i][1])
    T = [F.embedding(pad([items[i][0] for i in b], net.end), E).float() for b in TB]
    park = "cpu" if net.H * net.M > 1e7 else DEV; T = [h.to(park) for h in T]
    seen = [torch.cat([torch.tensor(items[i][1], device=DEV) + r * h.shape[1] for r, i in enumerate(b)]) for b, h in zip(TB, T)]
    where = [torch.cat([torch.arange(off[i], off[i] + len(items[i][1]), device=DEV) for i in b]) for b in TB]
    windows = next((s.windows for s in students if s.mu > 0), None)
    free = [F.embedding(w, E).float() for w in windows.to(DEV).split(32)] if windows is not None else None
    for s in students:
        s.start(net, items, E, off)
    del E
    want = None
    for L in range(net.n):
        l = net.block(L); before = want if any(s.inputs == "teacher" for s in students) else None; want = None
        want = torch.empty(n, net.H, device=DEV)
        for b, (h, sn, wh) in enumerate(zip(T, seen, where)):
            h = net.step(l, h.to(DEV)); want[wh] = h.flatten(0, 1)[sn]; T[b] = h.to(park)
        h = None
        if free is not None:
            free = [net.step(l, h) for h in free]
        note = [s.solve(net, L, l, want, before, free, keep) for s in students]
        del l
        if log and (L % every == every - 1 or L == net.n - 1):
            log(f"  block {L + 1:2d}: " + " ".join(f"{s.name}={s.left[-1]:.5f}({u},{r:.0e})" for s, (u, r) in zip(students, note)) + f" | {time.time() - t0:.0f}s, card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    T.clear(); torch.cuda.empty_cache(); W = net.head_weight(); out = {}

    def judge(h_rows, targets):
        return torch.cat([logits(net.final_norm(a), W).argmax(-1) == t for a, t in zip(h_rows.split(256), targets.split(256))]).cpu()
    ok = {}
    for i in used:
        t, v, s = items[i]; k = len(v) - s
        ok[i] = judge(want[off[i] + s - 1: off[i] + len(v) - 1], torch.tensor(t[-k:], device=DEV))
    out["teacher"] = ok
    for st in students:
        ok = {}
        for b, h in zip(st.B, st.S):
            for r, i in enumerate(b):
                t, v, s = items[i]; k = len(v) - s
                ok[i] = judge(h[r, s - 1: len(v) - 1].to(DEV), torch.tensor(t[-k:], device=DEV))
        out[st.name] = ok
    peak = torch.cuda.max_memory_allocated() / 1e9
    del T, want, W, free
    for st in students:
        st.S = st.P = None
    torch.cuda.empty_cache()
    return out, dict(seconds=round(time.time() - t0), card_GB=round(peak, 2))


def tally(ok):
    n = sum(len(x) for x in ok.values())
    return dict(items=len(ok), exact=sum(bool(x.all()) for x in ok.values()), tokens=n, tokens_right=round(sum(int(x.sum()) for x in ok.values()) / max(1, n), 5))


# ---------------------------------------------------------------- the whole model on the card, with a memory that goes on and off
class Whole:
    def __init__(self, net, full32=None):
        self.net = net
        self.m = AutoModelForCausalLM.from_pretrained(net.path, dtype=torch.bfloat16 if self._half(net) else torch.float32, device_map={"": DEV}).eval()
        full32 = net.M * net.n < 100000 if full32 is None else full32          # small models: store 32 bits and save the casts
        if full32:
            self.m.float()
        else:
            patch(self.m.model.layers); patch(self.m.model.norm)
            emb = self.m.model.embed_tokens
            emb.forward = types.MethodType(lambda s, x: F.embedding(x, s.weight).float(), emb)
            head = self.m.lm_head
            head.forward = types.MethodType(lambda s, x: logits(x, s.weight), head)
        self.mem, self.push, self.cache = None, None, None                     # cache = "offloaded": the attention cache of long prompts waits in main memory
        for L, l in enumerate(self.m.model.layers):
            for part, names in ((l.self_attn, SEVEN[:4]), (l.mlp, SEVEN[4:])):
                for name in names:
                    getattr(part, name).register_forward_hook(self._hook(L, name))

    @staticmethod
    def _half(net):
        return next(iter(net.tensor(k, DEV).dtype for k in net.files if k.endswith("down_proj.weight"))) != torch.float32

    def _hook(self, L, name):
        def hook(_m, a, o):
            if self.mem is None or name not in self.mem[L]:
                return o
            U, V = self.mem[L][name]; d = a[0] @ U
            d = d if V is None else d @ V
            if self.push is not None and name == "down_proj":
                self.push.append((d.square().sum(-1).mean() / o.square().sum(-1).mean()).sqrt().item())
            return o + d
        return hook

    def put(self, mem=None):
        """Memory on (or off). A memory is one entry per block: the two factors for down_proj, or a dictionary with factors for several matrices."""
        if mem is None:
            self.mem = None; return
        self.mem = [{n: tuple(None if x is None else x.to(DEV).float() for x in p) for n, p in (b if isinstance(b, dict) else {"down_proj": b}).items()} for b in mem]

    def greedy(self, prompts, limits, bs=None):
        bs = bs or (32 if self.net.H * self.net.M < 2e7 else 8)                # Qwen3-4B leaves 3 GB of the card for the attention cache
        END, order, out = self.net.end, sorted(range(len(prompts)), key=lambda i: (limits[i], len(prompts[i]))), [None] * len(prompts)
        for b in range(0, len(order), bs):
            ix = order[b:b + bs]; w = max(len(prompts[i]) for i in ix)
            ids = torch.tensor([[END] * (w - len(prompts[i])) + prompts[i] for i in ix], device=DEV)
            mask = torch.tensor([[0] * (w - len(prompts[i])) + [1] * len(prompts[i]) for i in ix], device=DEV)
            g = self.m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max(limits[i] for i in ix), do_sample=False, temperature=None, top_p=None, top_k=None, eos_token_id=END, pad_token_id=END, **({"cache_implementation": self.cache} if self.cache else {}))[:, w:].tolist()
            for i, r in zip(ix, g):
                out[i] = r[:r.index(END) + 1] if END in r else r
        return out

    def recite(self, items, bs=None):
        P = [[t[i] for i in v][:s] for t, v, s in items]; W = [[t[i] for i in v][s:] for t, v, s in items]
        G = self.greedy(P, [len(w) + 4 for w in W], bs)
        return G, [g == w for g, w in zip(G, W)]


def save_memory(path, mem):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(mem, str(path) + ".tmp")
    os.replace(str(path) + ".tmp", path)


def note(file, row):
    WORK.mkdir(parents=True, exist_ok=True)
    with open(WORK / file, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- texts
def passages():
    """The 420 SQuAD passages of paper 4 in its order, with their keys and questions."""
    P = json.loads((ROOT / "paper/paper4_data/passages.json").read_text(encoding="utf-8"))
    text, facts = {}, {}
    for a in json.loads((WORK / "dev-v1.1.json").read_text(encoding="utf-8"))["data"]:
        for p in a["paragraphs"]:
            for q in p["qas"]:
                text[q["id"]] = p["context"].strip()
                facts[q["id"]] = dict(question=q["question"].strip(), refs=sorted({x["text"] for x in q["answers"]}))
    for p in P:
        p["text"] = text[p["question_ids"][0]]; p["facts"] = [facts[q] for q in p["question_ids"]]
    return P


def ordinary_text(net, p):
    """The last 250,000 characters of a file. Conversations are put into the model's own format: Qwen3 opens every answer without thinking with an empty thinking block, and the taught requests have it too."""
    t = (ROOT / p).read_text(encoding="utf-8")[-250000:]
    return t.replace("<|im_start|>assistant\n", "<|im_start|>assistant\n" + net.think) if net.think else t


def ordinary(net, n=384, w=128):
    """Windows of ordinary text for the equation: chats and English prose, from the first 85% of each file as in paper 4."""
    out, files = [], ("data/squad/chats_smollm2.txt", "data/eval/wikitext2_val_v1.txt")
    for p in files:
        ids = net.ids(ordinary_text(net, p))
        B = [ids[i:i + w] for i in range(0, len(ids) - w + 1, w)]; B = B[:int(.85 * len(B))]; k = n // len(files)
        out += [B[i * len(B) // k] for i in range(k)]
    return torch.tensor(out)
