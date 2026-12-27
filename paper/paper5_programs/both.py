"""Facts told in one nap, with a second equation in every layer. As in say --learn, but with whole matrices: the last matrix of the MLP gets a change that brings the student to the teacher's state behind the layer. Here the output matrix of the
attention can get one, too, with the teacher's state behind the attention as its target. No gradient, no loss on words, both targets inside the same layer.
usage: both.py MODEL DIARY.jsonl FACTS.jsonl "HALVES:WEIGHT ..."      HALVES: mlp, att or both; WEIGHT of the told words against ordinary text (say has 0.3)"""
import gc, json, os, sys, time, types
import torch, torch.nn.functional as F
from ask_packed import ROOT, norm, right
from bigmem import DEV, WORK, Net, _linear, logits, ordinary, size
from tell_test import SHORT
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False
net = Net(sys.argv[1]); E = net.embed(); B = [net.block(L) for L in range(net.n)]; WEIGHT, LAM, HEAD = 0.3 * 3500, 1e-3, net.ids(net.head)
for l in B:
    l.zs = None
    def forward(self_, x, l=l):
        if l.zs is not None: l.zs.append(x)
        return _linear(self_, x)
    l.self_attn.o_proj.forward = types.MethodType(forward, l.self_attn.o_proj)


def att(l, h):
    """What enters the attention's output matrix, and the state behind the attention."""
    pos = torch.arange(h.shape[1], device=h.device)[None]; l.zs = []; x = l.self_attn(hidden_states=l.input_layernorm(h), position_embeddings=net.rot(h, pos), attention_mask=None, position_ids=pos)[0]; z, l.zs = l.zs[0], None; return z, h + x


def mlp(l, h):
    """What enters the MLP's last matrix, and the state behind the layer."""
    l.keys = []; o = h + l.mlp(l.post_attention_layernorm(h)); k, l.keys = l.keys[0], None; return k, o


def sums():
    """Ordinary text through the untouched model: for each layer and half the inverse-to-be of its sums."""
    W = ordinary(net).to(DEV); h = [F.embedding(w, E).float() for w in W.split(32)]; G = []
    for l in B:
        g = [0, 0]; out = []
        for x in h:
            z, x1 = att(l, x); k, x2 = mlp(l, x1); out.append(x2)
            for i, (q, y) in enumerate(((z, x1), (k, x2))): q = (q * size(y).rsqrt()[..., None]).flatten(0, 1); g[i] = g[i] + q.T @ q
        for i in (0, 1): g[i] = g[i] * (WEIGHT / W.numel()); g[i].diagonal().add_(LAM * g[i].diagonal().mean())
        G.append([x.cpu() for x in g]); h = out
    return G


def texts(diary):
    """For each question the teacher's and the student's words, which of the teacher's the student has, and from where on it counts: behind what it shares with all questions of its fact, or with any question of another one."""
    R = []
    for d in diary: r, x, c = net.ids(net.ask(d["key"])), net.ids(d["text"]), net.ids("\n\n" + d["hidden"]); R.append(dict(fact=d["hidden"], s=HEAD + r + x + [net.end], t=HEAD + c + r + x + [net.end], more=len(c)))
    same = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    for r in R: mates = [same(r["s"], q["s"]) for q in R if q is not r and q["fact"] == r["fact"]]; others = [same(r["s"], q["s"]) for q in R if q["fact"] != r["fact"]]; r["begin"] = max(min(mates, default=len(HEAD)), max(others, default=0))
    return R


def pad(X): n = max(map(len, X)); return F.embedding(torch.tensor([x + [net.end] * (n - len(x)) for x in X], device=DEV), E).float()


def nap(R, G, halves, heavy):
    """One common equation for each half of each layer. Gives the changes, and which share of what is asked for is left behind each layer."""
    P = [R[i:i + 24] for i in range(0, len(R), 24)]; T = [pad([r["t"] for r in p]) for p in P]; S = [pad([r["s"] for r in p]) for p in P]; D, left = [], []
    pick_t = [[torch.tensor([i for i in range(len(r["t"])) if i < len(HEAD) or i >= len(HEAD) + r["more"]][r["begin"]:], device=DEV) for r in p] for p in P]; pick_s = [[torch.arange(r["begin"], len(r["s"]), device=DEV) for r in p] for p in P]
    rows = lambda X, pick: torch.cat([x[i, a] for x, p in zip(X, pick) for i, a in enumerate(p)])
    def solve(g, K, want, O, on):
        w = (heavy * size(want).reciprocal()).sqrt()[:, None]; K, Q = K * w, (want - O) * w
        if not on: return None
        A = (g.to(DEV) + K.T @ K).double(); return torch.cholesky_solve((K.T @ Q).double(), torch.linalg.cholesky(A)).float()
    for l, g in zip(B, G):
        T1 = [att(l, x)[1] for x in T]; Z, S1 = zip(*[att(l, x) for x in S]); d1 = solve(g[0], rows(Z, pick_s), rows(T1, pick_t), rows(S1, pick_s), halves != "mlp"); S1 = [x + z @ d1 for x, z in zip(S1, Z)] if d1 is not None else list(S1); del Z
        T = [mlp(l, x)[1] for x in T1]; K, S2 = zip(*[mlp(l, x) for x in S1]); want = rows(T, pick_t); d2 = solve(g[1], rows(K, pick_s), want, rows(S2, pick_s), halves != "att"); before = rows(S2, pick_s) - want
        S = [x + k @ d2 for x, k in zip(S2, K)] if d2 is not None else list(S2); del K, S1, T1; D.append((d1, d2)); left.append(((rows(S, pick_s) - want).square().mean(-1) / size(want)).mean().item())
    return D, left


def run(x, D):
    h = F.embedding(x, E).float()
    for l, (d1, d2) in zip(B, D or [(None, None)] * len(B)):
        z, h = att(l, h); h = h if d1 is None else h + z @ d1; k, h = mlp(l, h); h = h if d2 is None else h + k @ d2
    return h


def answers(prompts, D, limit=24):
    out = []
    for i in range(0, len(prompts), 64):
        X = [list(p) for p in prompts[i:i + 64]]; start = [len(p) for p in X]; open_ = list(range(len(X)))
        for _ in range(limit):
            if not open_: break
            m = max(len(X[j]) for j in open_); h = run(torch.tensor([X[j] + [net.end] * (m - len(X[j])) for j in open_], device=DEV), D); last = torch.stack([h[r, len(X[j]) - 1] for r, j in enumerate(open_)]); best = logits(net.final_norm(last), net.head_weight()).argmax(-1).tolist(); go = []
            for j, b in zip(open_, best):
                if b != net.end: X[j].append(b); go.append(j)
            open_ = go
        out += [net.tok.decode(x[s:]) for x, s in zip(X, start)]
    return out


if __name__ == "__main__":
    t0 = time.time(); diary = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]; facts = [json.loads(l) for l in open(sys.argv[3], encoding="utf-8")]; Q = [(q, r) for f in facts for q, r in f["test"]]; ask = lambda q: net.ids(net.head + net.ask(q))
    K = [t["request"] for t in map(json.loads, open(ROOT / "data/eval/memory_tests_v2.jsonl", encoding="utf-8")) if t["kind"] == "facts"]; own = diary[::4]; G = sums(); R = texts(diary); V = ordinary(net, 400)[384:].to(DEV)
    print(f"{net.name}: {len(diary)} practice questions, {sum(len(r['s']) - r['begin'] for r in R)} words count; sums {time.time() - t0:.0f} s", flush=True); lp = lambda D: [logits(net.final_norm(run(x, D)), net.head_weight()).log_softmax(-1).cpu() for x in V.split(1)]
    base, before = lp(None), answers([ask(q) for q, _ in Q] + [ask(q) for q in K], None); n = len(Q); known = [i for i, k in enumerate(K) if right(SHORT.get(k, []), before[n + i])]
    for v in sys.argv[4].split():
        halves, heavy = v.split(":"); D = A = y = None; gc.collect(); torch.cuda.empty_cache() if DEV == "cuda" else None; t0 = time.time(); D, left = nap(R, G, halves, float(heavy)); s = time.time() - t0; A = answers([ask(q) for q, _ in Q] + [ask(q) for q in K] + [ask(d["key"]) for d in own], D, 32); c = lambda x: x.replace("*", "").split()
        new, common, practised = sum(right(r, a) for (_, r), a in zip(Q, A)), sum(right(SHORT.get(K[i], []), A[n + i]) for i in known), sum(c(a)[:12] == c(d["text"])[:12] for a, d in zip(A[n + len(K):], own)); y = lp(D); kl = sum((b.exp() * (b - c_)).sum(-1).mean().item() for b, c_ in zip(base, y)) / len(base)
        row = dict(model=net.name, halves=halves, weight=float(heavy), new_right=new, questions=n, common_right=common, common_before=len(known), practised_first_12_words=practised, practised=len(own), left_by_thirds=[round(x.mean().item(), 4) for x in torch.tensor(left).tensor_split(3)], left_last=round(left[-1], 4), kl_unseen=round(kl, 4), seconds=round(s, 1))
        print("BOTH", json.dumps(row), flush=True); open(WORK / "both.jsonl", "a").write(json.dumps(row) + "\n")
