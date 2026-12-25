"""When does a memory go on by itself, and what does that cost? Paper 4's rule (Section 5): a memory goes on if it finds the request more likely than the untouched model does and if its log-probability per token is above a limit.
The limit comes from every second taught request; all other requests are the test.
usage: switch.py MODEL MEMORY:N[,MEMORY:N...]       N = number of passages that the memory was taught (the first N of the list)"""
import random, re, sys
from bigmem import *
from capacity import taught, KEEP
from damage import KNOW, READ
torch.backends.cuda.matmul.allow_tf32 = False      # damage.py allows it; a memory without ordinary text needs full 32 bits

E = (ROOT / "paper/paper4_programs/switch3.py").read_text(encoding="utf-8"); E = E[E.index('E = """') + 7:]; EVERYDAY = E[:E.index('"""')].split("|")


def requests(net, N):
    P, allp = taught(net), passages(); r = random.Random(3); names = {p["n"] for p in P[:KEEP]}; held = [p for p in allp if p["n"] not in names]
    chat = (ROOT / "data/squad/chats_smollm2.txt").read_text(encoding="utf-8"); own = [x.strip() for x in re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", chat, re.S)]; own = [x for x in dict.fromkeys(own) if 3 < len(x.split()) < 40 and not x.startswith("Here is the text")]; r.shuffle(own)
    F = [(p, f["question"]) for p in P[:N] for f in p["facts"]]; r.shuffle(F); G = [(p, f["question"]) for p in held for f in p["facts"]]; r.shuffle(G)
    s = [x for p in P[:N] for x in re.split(r"(?<=[.])\s+", p["text"]) if 8 <= len(x.split()) <= 18]; r.shuffle(s)
    return {"taught requests": [("", p["key"]) for p in P[:N]], "questions on the taught passages": [("", q) for _, q in F[:150]], "questions on other passages": [("", q) for _, q in G[:100]], "a taught passage in the prompt": [(READ + p["text"], q) for p, q in F[150:250]], "facts": [("", q) for q, _ in KNOW],
            "copy a sentence of a taught passage": [("", f"Repeat this sentence word for word: {x}") for x in s[:100]], "chat requests": [("", x) for x in own[:100]], "everyday requests": [("", x) for x in EVERYDAY], "same form, a text that no memory holds": [("", p["key"]) for p in held]}


def score(w, Q):                               # log-probability of the whole request, in its place in the prompt
    out = [0.0] * len(Q); X = []
    for ctx, q in Q:
        a, b = w.net.ids(w.net.head + ctx), w.net.ids(w.net.ask(q)); X.append((a + b, len(a)))
    for b in batches([len(x) for x, _ in X], 4096):
        h = w.m.model(input_ids=pad([X[i][0] for i in b], w.net.end)).last_hidden_state
        for r, i in enumerate(b):
            x, a = X[i]; lp = w.m.lm_head(h[r, a - 1:len(x) - 1]).float().log_softmax(-1); out[i] = lp.gather(1, torch.tensor(x[a:], device=DEV)[:, None]).sum().item()
    return torch.tensor(out), torch.tensor([len(x) - a for x, a in X])


if __name__ == "__main__":
    net = Net(sys.argv[1]); w = Whole(net); done = {}
    for spec in sys.argv[2].split(","):
        name, N = spec.split(":"); N = int(N)
        if N not in done:
            w.put(); done[N] = (R := requests(net, N), {k: score(w, Q) for k, Q in R.items()})
        R, off = done[N]; w.put(torch.load(WORK / "mem" / net.name / f"{name}.pt")); on = {k: score(w, Q) for k, Q in R.items()}
        per = on["taught requests"][0] / on["taught requests"][1]; lim = per[::2].min().item() - .05
        rule = {k: (on[k][0] > off[k][0]) & (on[k][0] / on[k][1] > lim) for k in R}; first = {k: on[k][0] > off[k][0] for k in R}
        ordinary = [k for k in R if k != "taught requests" and not k.startswith("same form")]
        row = dict(model=net.name, memory=name, passages=N, limit_per_token=round(lim, 2), taught_mean_per_token=round(per.mean().item(), 2), taught_on=[int(rule["taught requests"][1::2].sum()), len(per[1::2])],
                   ordinary_wrongly_on=[sum(int(rule[k].sum()) for k in ordinary), sum(len(R[k]) for k in ordinary)], wrongly_on={k: [int(rule[k].sum()), len(R[k])] for k in R if k != "taught requests"}, first_condition_only={k: int(first[k].sum()) for k in R if k != "taught requests"},
                   best_ordinary_per_token=round(max((on[k][0] / on[k][1]).max().item() for k in ordinary), 2), examples=[R[k][int(i)][1][:80] for k in ordinary for i in rule[k].nonzero().flatten()[:2]])
        print("SWITCH", row, flush=True); note("switch.jsonl", row); w.put()
