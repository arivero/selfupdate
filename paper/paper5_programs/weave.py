"""Weaving: the layers of a model are taught in groups that overlap from one pass to the next, (1,2) (3,4) (5,6) ... and then (2,3) (4,5) (6,7) ...

Every layer keeps a loss of its own, its output against the teacher's state right behind the same layer. Within a group the gradient of a later layer's loss also
reaches the layers before it, so a layer hears what its output does to its neighbour. Nothing passes from one group to another. A pass starts from the adapters that
the pass before has left.

usage: weave.py MODEL PASSES [RATE] [SEED] [PASSAGES]
PASSES are written SPAN@OFFSET:STEPS, with commas between them:
  2@0:200,2@1:200      the weave
  2@0:200x,2@1:200x    the same with the gradient cut between the two layers: the control
  1@0:200,1@0:200      two passes over single layers
  1@0:400              one pass with as many steps for each layer
  27-28:400            only these layers, as one group; the others stay as they are (for a model that has learned already: WEAVE_START=ADAPTERS)
WEAVE_AHEAD=1: a token's error counts more if the teacher's state is small one and two layers farther up, where the same error will weigh more. The sizes come from the
untouched model before the lesson, every layer has the same rule, and what is reported keeps the plain weights.
The adapters go to weave/MODEL_PASSES_... in the work folder, in the format of the PEFT library."""
import json, os, re, sys
from bigmem import *
from capacity import taught, KEEP

RANK, SCALE, BATCH, PIECES, HELD = 64, 2.0, 16, 8, 8                              # one of every HELD pieces of ordinary text is never learned from
OUT = Path(os.environ.get("WEAVE_OUT", WORK / "weave"))


def adapt(l, given, gen):
    """puts adapters on all seven matrices of a layer: new ones, or those of the pass before"""
    par = {}
    for part, names in ((l.self_attn, SEVEN[:4]), (l.mlp, SEVEN[4:])):
        for name in names:
            m = getattr(part, name)
            A, B = given[name] if given else (torch.randn(m.in_features, RANK, device=DEV, generator=gen) / math.sqrt(3 * RANK), torch.zeros(RANK, m.out_features, device=DEV))
            A, B = torch.nn.Parameter(A.to(DEV).float()), torch.nn.Parameter(B.to(DEV).float()); par[name] = (A, B)

            def forward(self, x, A=A, B=B):                                        # training steps run in bfloat16 (autocast), everything that is kept in 32 bits
                w = self.weight if torch.is_autocast_enabled("cuda") else self.weight.float()
                return F.linear(x, w, self.bias) + SCALE * (x @ A) @ B
            m.forward = types.MethodType(forward, m)
    return par


def ahead(per_layer, L, seen=slice(None)):
    """what to multiply the weights of layer L with: 1/2 + 1/3 of the weights one layer up + 1/6 of those two layers up, each relative to layer L's and with mean 1"""
    w = per_layer[L]; one = per_layer[min(L + 1, len(per_layer) - 1)]; two = per_layer[min(L + 2, len(per_layer) - 1)]; a, b = one / w, two / w
    return .5 + a / (3 * a[seen].mean()) + b / (6 * b[seen].mean())


def one_pass(net, items, windows, mem, span, offset, steps, cut, rate, gen, cpu, only=None):
    N, E, END = len(items), net.embed(), net.end; stack = lambda X: torch.nn.utils.rnn.pad_sequence(X, batch_first=True); order = []
    TB = batches([len(t) for t, _, _ in items], 16384); T = [F.embedding(pad([items[i][0] for i in b], END), E).float() for b in TB]
    S = [F.embedding(torch.tensor([t[k] for k in v], device=DEV), E).float() for t, v, _ in items]; SB = batches([len(v) for _, v, _ in items], 16384)
    free = torch.cat([F.embedding(x, E).float() for x in windows.to(DEV).split(32)]); P = free; del E
    seen = torch.tensor([i for i in range(len(P)) if i % HELD != HELD - 1]); held = torch.tensor([i for i in range(len(P)) if i % HELD == HELD - 1]); left, moved = [], []
    if os.environ.get("WEAVE_AHEAD"):
        WT, WF, X, G = [], [], [x.clone() for x in T], free
        for L in range(net.n):
            l = net.block(L); q = [None] * N
            for b, ix in enumerate(TB):
                X[b] = net.step(l, X[b])
                for r, i in enumerate(ix): q[i] = X[b][r, torch.tensor(items[i][1], device=DEV)].square().mean(-1)
            q = torch.cat(q); WT.append(1 / q.clamp_min(1e-3 * q.median())); G = torch.cat([net.step(l, x) for x in G.split(32)]); q = G[seen].square().mean(-1); lo = 1e-3 * q.median(); WF.append(1 / G.square().mean(-1).clamp_min(lo)); del l
        lengths = [len(v) for _, v, _ in items]
    edges = [0] + list(range(offset or span, net.n, span)) + [net.n]; groups = [range(a, b) for a, b in zip(edges, edges[1:]) if a < b]
    if only: groups = [range(L, L + 1) for L in range(only.start)] + [only] + [range(L, L + 1) for L in range(only.stop, net.n)]
    for group in groups:
        layers, aim, w, goal, wf, pars = [net.block(L) for L in group], [], [], [], [], []
        for l in layers:                                                          # the teacher and the untaught model go ahead: the targets of every layer
            Y = [None] * N
            for b, ix in enumerate(TB):
                T[b] = net.step(l, T[b])
                for r, i in enumerate(ix): Y[i] = T[b][r, torch.tensor(items[i][1], device=DEV)]
            lo = 1e-3 * torch.cat([y.square().mean(-1) for y in Y]).median(); aim.append(Y); w.append([1 / y.square().mean(-1).clamp_min(lo) for y in Y])
            free = torch.cat([net.step(l, x) for x in free.split(32)]); goal.append(free); q = free.square().mean(-1); wf.append(1 / q.clamp_min(1e-3 * q[seen].median()))
        for l, L in zip(layers, group): pars.append(adapt(l, mem.get(L), gen))
        lw, lf = w, wf
        if os.environ.get("WEAVE_AHEAD"): lw, lf = [[a * f for a, f in zip(w[n], ahead(WT, L).split(lengths))] for n, L in enumerate(group)], [wf[n] * ahead(WF, L, seen) for n, L in enumerate(group)]
        flat = [p for par in pars for ab in par.values() for p in ab]; fresh = [p.detach().clone() for p in flat]; slower = 1.0
        while True:                                                               # a lesson that runs away starts again with half the rate
            opt, best, lately = torch.optim.Adam(flat, lr=rate, fused=True), None, None; bad = 0
            with torch.enable_grad():
                for s in range(steps if only is None or group == only else 0):
                    if len(order) < min(BATCH, N): order += torch.randperm(N, generator=cpu).tolist()
                    b, order = order[:BATCH], order[BATCH:]; k = seen[torch.randint(len(seen), (PIECES,), generator=cpu)]
                    for g in opt.param_groups: g["lr"] = slower * rate * min(1, (s + 1) / 30) * (1 - .95 * s / steps)
                    x, f, loss = stack([S[i] for i in b]), P[k], 0
                    for n, l in enumerate(layers):
                        if cut and n: x, f = x.detach(), f.detach()
                        with torch.autocast("cuda", dtype=torch.bfloat16): x, f = net.step(l, x), net.step(l, f)
                        q = stack([lw[n][i] for i in b]); loss = loss + ((x.float() - stack([aim[n][i] for i in b])).square().mean(-1) * q).sum() / (q > 0).sum() + ((f.float() - goal[n][k]).square().mean(-1) * lf[n][k]).mean()
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                    if s % 10 == 9 or s == steps - 1:                             # compared with the best that it has been, so that a slow rise is noticed as well
                        now = loss.item(); lately = now if lately is None else .7 * lately + .3 * now; best = lately if best is None or lately < best else best
                        if s > 40 and not now < 3 * best: bad = s + 1; break
            if not bad or slower < .1: break
            slower /= 2; print(f"   layers {[L + 1 for L in group]}: the loss rose from {best:.4f} to {now:.4f} at step {bad}; once more with {slower:g} of the rate", flush=True)
            for p, q in zip(flat, fresh): p.data.copy_(q)
        for n, (l, L) in enumerate(zip(layers, group)):                           # the taught student and its ordinary text climb through the group
            err = 0.0
            for b in SB:
                o = net.step(l, stack([S[i] for i in b]))
                for r, i in enumerate(b): S[i] = o[r, :len(S[i])].clone(); err += ((S[i] - aim[n][i]).square().mean(-1) * w[n][i]).mean().item() / N
            P = torch.cat([net.step(l, x) for x in P.split(32)]); m = (P - goal[n]).square().mean(-1) * wf[n]; left.append(err); moved.append((m[seen].mean().item(), m[held].mean().item()))
            mem[L] = {name: (A.detach(), B.detach()) for name, (A, B) in pars[n].items()}
    W = net.head_weight(); ok = {}
    for i, (t, v, s) in enumerate(items): k = len(v) - s; ok[i] = (logits(net.final_norm(S[i][s - 1:len(v) - 1]), W).argmax(-1) == torch.tensor(t[-k:], device=DEV)).cpu()
    return ok, left, moved


def start_from(folder):
    from safetensors.torch import load_file
    X, c, mem = load_file(Path(folder) / "adapter_model.safetensors"), json.loads((Path(folder) / "adapter_config.json").read_text()), {}
    for key in X:
        if key.endswith(".lora_A.weight"): g = re.search(r"layers\.(\d+)\.\w+\.(\w+)\.lora_A", key); mem.setdefault(int(g[1]), {})[g[2]] = (X[key].T.float() * c["lora_alpha"] / c["r"] / SCALE, X[key.replace("lora_A", "lora_B")].T.float())
    return mem


def save(net, mem, folder, model):
    from safetensors.torch import save_file
    X = {}; folder.mkdir(parents=True, exist_ok=True)
    for L, par in mem.items():
        for name, (A, B) in par.items():
            key = f"base_model.model.model.layers.{L}.{'mlp' if name in SEVEN[4:] else 'self_attn'}.{name}"; X[key + ".lora_A.weight"], X[key + ".lora_B.weight"] = A.T.contiguous().cpu(), B.T.contiguous().cpu()
    save_file(X, folder / "adapter_model.safetensors"); (folder / "adapter_config.json").write_text(json.dumps(dict(peft_type="LORA", task_type="CAUSAL_LM", base_model_name_or_path=model, r=RANK, lora_alpha=int(SCALE * RANK), lora_dropout=0.0, bias="none", target_modules=list(SEVEN)), indent=1))


if __name__ == "__main__":
    if len(sys.argv) < 3: sys.exit(__doc__)
    model, passes = sys.argv[1], [re.fullmatch(r"(\d+)([@-])(\d+):(\d+)(x?)", p) for p in sys.argv[2].split(",")]; rate, seed, N = float(sys.argv[3]) if len(sys.argv) > 3 else 1e-3, int(sys.argv[4]) if len(sys.argv) > 4 else 1, int(sys.argv[5]) if len(sys.argv) > 5 else 32
    net = Net(model); items = [net.shown(p["key"], p["text"]) for p in taught(net)[:KEEP][:N]]; windows = ordinary(net); gen, cpu = torch.Generator(DEV).manual_seed(seed), torch.Generator().manual_seed(seed); mem, t0 = start_from(os.environ["WEAVE_START"]) if "WEAVE_START" in os.environ else {}, time.time()
    for n, p in enumerate(passes):
        span, offset, steps, cut, only = int(p[1]), int(p[3]), int(p[4]), p[5] == "x", range(int(p[1]) - 1, int(p[3])) if p[2] == "-" else None
        ok, left, moved = one_pass(net, items, windows, mem, 1 if only else span, 0 if only else offset, steps, cut, rate, gen, cpu, only); t = tally(ok)
        row = dict(model=net.name, passes=sys.argv[2], ahead=bool(os.environ.get("WEAVE_AHEAD")), **{"pass": n + 1}, rate=rate, seed=seed, exact=t["exact"], tokens_right=t["tokens_right"], left_last=round(left[-1], 6), moved_seen=round(moved[-1][0], 6), moved_unseen=round(moved[-1][1], 6), layers=net.n, left=[round(x, 5) for x in left], seconds=round(time.time() - t0))
        print(f"{net.name} {sys.argv[2]} rate {rate:g} seed {seed}{", ahead" if os.environ.get("WEAVE_AHEAD") else ""}, pass {n + 1} ({p[0]}), all {net.n} layers: {t['exact']} of {N}, {100 * t['tokens_right']:.2f}%, error left {left[-1]:.4f}, ordinary moved {moved[-1][0]:.4f}, unseen {moved[-1][1]:.4f}, {time.time() - t0:.0f} s", flush=True)
        print("   error left behind the last four layers, in thousandths: " + " ".join(f"{1000 * x:.2f}" for x in left[-4:]) + "; unseen ordinary text moved: " + " ".join(f"{1000 * x[1]:.2f}" for x in moved[-4:]), flush=True)
        OUT.mkdir(exist_ok=True); open(OUT / "weave.jsonl", "a").write(json.dumps(row) + "\n")
    save(net, mem, OUT / f"{net.name}_{sys.argv[2].replace('@', '-').replace(':', '-').replace(',', '_')}_{rate:g}_{seed}{'_ahead' if os.environ.get('WEAVE_AHEAD') else ''}", model)
