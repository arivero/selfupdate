"""Training instead of the equation: adapters on all seven matrices of a block, taught with Adam on that block's own loss, one block after the other on the finished blocks below it (Section 9 of paper 4, `sequential` of paper 1).
No gradient leaves a block. usage: train_sweep.py MODEL JOB[,JOB...]   JOB = N passages, then sSTEPS rRANK uMU (weight of the loss on ordinary text) bBATCH eLR aFROM-TO (blocks that are taught), n (protect the neighbours of the taught requests too, see neighbours.py), q (teach the model's own questions about the passages too, see selfmade.py), d (only the matrix that the equation changes), e.g. 32s400r64u1"""
import re, sys
from bigmem import *
from capacity import taught, KEEP

READ = "\n\nYou remember this text:\n"                                            # as in damage.py

SCALE = 2.0


def parse(j):
    g = re.fullmatch(r"(\d+)s(\d+)r(\d+)(?:u([\d.]+))?(?:b(\d+))?(?:e([\d.]+(?:e-?\d+)?))?(?:a(\d+)-(\d+))?(n)?(q)?(d)?", j); assert g, j
    return dict(N=int(g[1]), steps=int(g[2]), rank=int(g[3]), mu=float(g[4] or 0), mb=int(g[5] or 16), lr=float(g[6] or 1e-3), active=set(range(int(g[7]) - 1, int(g[8]))) if g[7] else None, near=bool(g[9]), own=bool(g[10]), only=("down_proj",) if g[11] else SEVEN)


def adapt(l, rank, gen, only=SEVEN):
    par = {}
    for part, names in ((l.self_attn, SEVEN[:4]), (l.mlp, SEVEN[4:])):
        for name in names:
            if name not in only:
                continue
            m = getattr(part, name)
            A = torch.nn.Parameter(torch.randn(m.in_features, rank, device=DEV, generator=gen) / math.sqrt(3 * rank)); B = torch.nn.Parameter(torch.zeros(rank, m.out_features, device=DEV)); par[name] = (A, B)

            def forward(self, x, A=A, B=B):    # training steps run in 16 bits (autocast), everything that is kept is computed in 32
                w = self.weight if torch.is_autocast_enabled("cuda") else self.weight.float()
                return F.linear(x, w, self.bias) + SCALE * (x @ A) @ B
            m.forward = types.MethodType(forward, m)
    return par


def train(net, items, j, windows, log=print):
    t0 = time.time(); torch.cuda.reset_peak_memory_stats(); N = len(items); gen = torch.Generator(DEV).manual_seed(1); cpu = torch.Generator().manual_seed(1); E = net.embed(); END = net.end
    TB = batches([len(t) for t, _, _ in items], 16384); T = [F.embedding(pad([items[i][0] for i in b], END), E).float() for b in TB]
    S = [F.embedding(torch.tensor([t[k] for k in v], device=DEV), E).float() for t, v, _ in items]; mem, left, moved = [], [], []
    wait = "cpu" if net.H * net.M > 1e7 else DEV      # large models: the states of the ordinary text wait in main memory
    free = torch.cat([F.embedding(x, E).float().to(wait) for x in windows.to(DEV).split(32)]) if j["mu"] else None; P = free; NF = NP = []; NM = []
    if j["near"]:
        X = [x["ids"] for x in json.loads((WORK / f"neighbours_{net.name}.json").read_text())]; NB = batches([len(x) for x in X], 1536)
        NF = NP = [F.embedding(pad([X[i] for i in b], END), E).float().to(wait) for b in NB]; NM = [torch.tensor([[1.0] * len(X[i]) + [0.0] * (h.shape[1] - len(X[i])) for i in b], device=DEV) for b, h in zip(NB, NF)]
    del E; order = []; SB = batches([len(v) for _, v, _ in items], 16384); stack = lambda X: torch.nn.utils.rnn.pad_sequence(X, batch_first=True)
    for L in range(net.n):
        l = net.block(L); Y = [None] * N
        for b, ix in enumerate(TB):
            T[b] = net.step(l, T[b])
            for r, i in enumerate(ix):
                Y[i] = T[b][r, torch.tensor(items[i][1], device=DEV)]
        lo = 1e-3 * torch.cat([y.square().mean(-1) for y in Y]).median(); w = [1 / y.square().mean(-1).clamp_min(lo) for y in Y]
        if free is not None:
            free = torch.cat([net.step(l, x.to(DEV)).to(wait) for x in free.split(32)]); wf = 1 / floor(torch.cat([x.to(DEV).square().mean(-1) for x in free.split(32)])).to(wait)
        NF = [net.step(l, x.to(DEV)).to(wait) for x in NF]; NW = [m / size(x.to(DEV)) for x, m in zip(NF, NM)]
        if j["active"] is not None and L not in j["active"]:                   # this block stays as it is
            for b in SB:
                o = net.step(l, stack([S[i] for i in b]))
                for r, i in enumerate(b):
                    S[i] = o[r, :len(S[i])].clone()
            P = torch.cat([net.step(l, x.to(DEV)).to(wait) for x in P.split(32)]) if free is not None else None; NP = [net.step(l, x.to(DEV)).to(wait) for x in NP]; left.append(float("nan")); moved.append(0.0); mem.append({}); del l; continue
        par = adapt(l, j["rank"], gen, j["only"]); flat = [p for ab in par.values() for p in ab]; opt = torch.optim.Adam(flat, lr=j["lr"], fused=True)
        with torch.enable_grad():
            for s in range(j["steps"]):
                if len(order) < min(j["mb"], N):
                    order += torch.randperm(N, generator=cpu).tolist()
                b, order = order[:j["mb"]], order[j["mb"]:]
                for g in opt.param_groups:
                    g["lr"] = j["lr"] * min(1, (s + 1) / 30) * (1 - .95 * s / j["steps"])
                x, y, q = stack([S[i] for i in b]), stack([Y[i] for i in b]), stack([w[i] for i in b])
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    o = net.step(l, x); k = torch.randint(len(P), (8,), generator=cpu) if free is not None else None; f = None if k is None else net.step(l, P[k].to(DEV))
                    z = int(torch.randint(len(NP), (1,), generator=cpu)) if NP else None; v = None if z is None else net.step(l, NP[z].to(DEV))
                loss = ((o.float() - y).square().mean(-1) * q).sum() / (q > 0).sum()
                if k is not None:
                    loss = loss + j["mu"] * ((f.float() - free[k].to(DEV)).square().mean(-1) * wf[k].to(DEV)).mean()
                if z is not None:
                    loss = loss + j["mu"] * ((v.float() - NF[z].to(DEV)).square().mean(-1) * NW[z]).sum() / NM[z].sum()
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        err = 0.0
        for b in SB:
            o = net.step(l, stack([S[i] for i in b]))
            for r, i in enumerate(b):
                S[i] = o[r, :len(S[i])].clone(); err += ((S[i] - Y[i]).square().mean(-1) * w[i]).mean().item() / N
        left.append(err)
        if free is not None:
            P = torch.cat([net.step(l, x.to(DEV)).to(wait) for x in P.split(32)]); moved.append((((P - free).square().mean(-1)) * wf).mean().item())
        NP = [net.step(l, x.to(DEV)).to(wait) for x in NP]
        mem.append({n: ((SCALE * A).detach().cpu(), B.detach().cpu()) for n, (A, B) in par.items()}); del l, par, flat, opt, Y
        if L % 7 == 6 or L == net.n - 1:
            log(f"  block {L + 1:2d}: error left {left[-1]:.5f}" + (f", ordinary text moved {moved[-1]:.5f}" if moved else "") + f" | {time.time() - t0:.0f}s, card {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
    W = net.head_weight(); ok = {}
    for i, (t, v, s) in enumerate(items):
        k = len(v) - s; ok[i] = (logits(net.final_norm(S[i][s - 1:len(v) - 1]), W).argmax(-1) == torch.tensor(t[-k:], device=DEV)).cpu()
    return mem, ok, left, moved, dict(seconds=round(time.time() - t0), card_GB=round(torch.cuda.max_memory_allocated() / 1e9, 2))


if __name__ == "__main__":
    net = Net(sys.argv[1]); P = taught(net)[:KEEP]
    for job in sys.argv[2].split(","):
        j = parse(job); I = [net.shown(p["key"], p["text"]) for p in P[:j["N"]]]; extra = 0
        if j["own"]:                                                           # the teacher has the passage in its system turn, the student has the bare question
            T = {p["n"]: p["text"] for p in P[:j["N"]]}; a = net.ids(net.head)
            for x in json.loads((WORK / f"selfmade_{net.name}.json").read_text(encoding="utf-8")):
                if x["passage"] in T:
                    c, q = net.ids(READ + T[x["passage"]]), net.ids(net.ask(x["question"])); full = a + c + q + x["ids"]; I.append((full, list(range(len(a))) + list(range(len(a) + len(c), len(full))), len(a) + len(q))); extra += 1
        mem, ok, left, moved, info = train(net, I, j, ordinary(net) if j["mu"] else None); t = tally({i: ok[i] for i in range(j["N"])})
        if extra: info["own_questions"], info["own_answers_exact"] = extra, sum(bool(ok[i].all()) for i in range(j["N"], len(I)))
        row = dict(model=net.name, job=job, method="training", passages=j["N"], units=net.M, blocks=net.n, tokens_text=t["tokens"], steps=j["steps"], rank=j["rank"], mu=j["mu"], batch=j["mb"], lr=j["lr"], neighbours=j["near"], matrices=len(j["only"]), blocks_used=len(j["active"]) if j["active"] else net.n, exact=t["exact"], tokens_right=t["tokens_right"], left_mid=round(left[net.n // 2], 6), left_last=round(left[-1], 6), ordinary_moved=round(moved[-1], 5) if moved else None, sweep=info)
        print("TRAINED", row, flush=True); note("train.jsonl", row); save_memory(WORK / "mem" / net.name / f"{job}.pt", mem)
