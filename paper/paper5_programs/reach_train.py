"""Is it enough to teach the blocks with full range? Block-by-block training as in train_sweep.py, for any small model of the transformers library, with adapters in chosen blocks only.
usage: reach_train.py MODEL_FOLDER JOB[,JOB...] [N passages] [STEPS]       JOB: all, long (full attention), other (the rest), upper, or a list of blocks such as 6+12. The whole model is in memory; see reach.py for the prompts"""
import json, math, os, random, sys, time, types
from pathlib import Path

sys.argv, args = [sys.argv[0], sys.argv[1], "0"], sys.argv[1:]
src = Path(__file__).with_name("reach.py").read_text(encoding="utf-8"); exec(src[:src.index("missing, exact, sizes")])          # the model, its blocks and the prompts
import torch.nn.functional as F
jobs, N, STEPS, RANK, SCALE, MU = args[1].split(","), int(args[2]) if len(args) > 2 else 16, int(args[3]) if len(args) > 3 else 400, 64, 2.0, 1.0; H, n = cfg.hidden_size, len(layers); torch.manual_seed(1)
root = Path(__file__).resolve().parents[2]; prose = ids((root / "data/eval/wikitext2_val_v1.txt").read_text(encoding="utf-8")[-250000:]); prose = [prose[i:i + 128] for i in range(0, len(prose) - 127, 128)]; cut = int(.85 * len(prose)); windows, unseen = [prose[i * cut // 192] for i in range(192)], prose[cut:][:24]
out1 = lambda o: (o[0] if isinstance(o, tuple) else o)


def start(batch):                                              # what enters the first block, and how the model calls its blocks for this length
    calls = [None] * n; hooks = [l.register_forward_pre_hook(lambda m, a, k, i=i: calls.__setitem__(i, (a[0] if a else k["hidden_states"], a[1:], {x: y for x, y in k.items() if x != "hidden_states"})), with_kwargs=True) for i, l in enumerate(layers)]
    model(input_ids=torch.tensor(batch, device=dev), use_cache=False, logits_to_keep=1); [h.remove() for h in hooks]; return calls[0][0].clone(), [c[1:] for c in calls]          # the scores of all tokens would fill the memory


run = lambda i, h, how: out1(layers[i](h, *how[i][0], **how[i][1]))
I = [prompts(p) for p in P[:N]]; T0 = [start([f]) for f, _, _ in I]; S0 = [start([[f[i] for i in s]]) for f, s, _ in I]; W0, how_w = start(windows); how_1 = start(windows[:1])[1]
linears = [[m for m in l.modules() if isinstance(m, torch.nn.Linear)] for l in layers]


def wrap(m):
    A, B = torch.nn.Parameter(torch.randn(m.in_features, RANK, device=dev) / math.sqrt(3 * RANK)), torch.nn.Parameter(torch.zeros(RANK, m.out_features, device=dev)); m.forward = types.MethodType(lambda s, x: F.linear(x, s.weight, s.bias) + SCALE * (x @ A) @ B, m); return A, B


for job in jobs:
    which = {"all": range(n), "upper": range(n // 2, n), "long": [i for i in range(n) if kinds[i] == "full_attention"], "other": [i for i in range(n) if kinds[i] != "full_attention"]}.get(job) or [int(x) - 1 for x in job.split("+")]; t0 = time.time()
    T, S, free, kept = [h for h, _ in T0], [h for h, _ in S0], W0, W0; r = random.Random(1); order, left, spent = [], [], 0
    for i in range(n):
        T = [run(i, h, how) for h, (_, how) in zip(T, T0)]; Y = [h[0, torch.tensor(s, device=dev)] for h, (_, s, _) in zip(T, I)]; free = run(i, free, how_w); w, wf = [1 / y.square().mean(-1).clamp_min(1e-9) for y in Y], 1 / free.square().mean(-1).clamp_min(1e-9)
        if i in which:
            par = [p for m in linears[i] for p in wrap(m)]; opt = torch.optim.Adam(par, lr=1e-3)
            with torch.enable_grad():
                for s in range(STEPS):
                    for g in opt.param_groups: g["lr"] = 1e-3 * min(1, (s + 1) / 30) * (1 - .95 * s / STEPS)
                    if len(order) < 8: order += r.sample(range(N), N)
                    b, order = order[:8], order[8:]; k = [r.randrange(len(windows)) for _ in range(4)]; count = sum(len(Y[j]) for j in b); opt.zero_grad()
                    loss = sum(((run(i, S[j], S0[j][1])[0] - Y[j]).square().mean(-1) * w[j]).sum() for j in b) / count + MU * ((run(i, kept[k], how_1) - free[k]).square().mean(-1) * wf[k]).mean(); loss.backward(); opt.step()
            spent += 1
        S = [run(i, h, how) for h, (_, how) in zip(S, S0)]; kept = run(i, kept, how_w); left.append(sum(((h[0] - y).square().mean(-1) * v).mean().item() for h, y, v in zip(S, Y, w)) / N)
    good = words = total = 0
    for f, s, a in I:                                          # the assembled model on the student's prompt: is every token of the text its first choice?
        q = [f[j] for j in s]; k = len(f) - a; said = model(input_ids=torch.tensor([q], device=dev), use_cache=False).logits[0, -k - 1:-1].argmax(-1).tolist(); good += said == f[a:]; words += sum(x == y for x, y in zip(said, f[a:])); total += k
    first = lambda: torch.cat([model(input_ids=torch.tensor(unseen[i:i + 2], device=dev), use_cache=False).logits.argmax(-1) for i in range(0, len(unseen), 2)]); on = first(); [m.__dict__.pop("forward", None) for l in linears for m in l]; same = (first() == on).float().mean().item()
    row = dict(model=Path(folder).name, job=job, passages=N, steps=STEPS, blocks_taught=spent, blocks=n, exact=good, tokens_right=round(words / total, 5), left_last=round(left[-1], 5), same_next_word=round(same, 4), seconds=round(time.time() - t0)); print("REACH", row, flush=True)
    with open(os.environ.get("PAPER5_WORK", ".") + "/reach_train.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
