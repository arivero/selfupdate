"""Ordinary requests that resemble the memory's own, with the untouched model's own answers: copy a sentence, read a passage in the prompt, a request in the taught form for a text that is not in memory, a bare question.
train_sweep.py protects them (job letter n). The passages are in no memory of up to 128 passages and in no test of damage.py. usage: neighbours.py MODEL"""
import random, re, sys
from bigmem import *
from capacity import taught, KEEP
from damage import READ

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; net = Net(sys.argv[1]); w = Whole(net); P = passages(); listed = [p for p in P if p["right"]]
    tests = {p["n"] for p in listed[KEEP:]} | {p["n"] for p in P if not p["right"]}; Q = [p for p in taught(net)[128:KEEP] if p["n"] not in tests]; r = random.Random(29)
    S = [x for p in Q for x in re.split(r"(?<=[.])\s+", p["text"]) if 8 <= len(x.split()) <= 18]; r.shuffle(S); F = [(p, f["question"]) for p in Q for f in p["facts"]]; r.shuffle(F); K = [p["key"] for p in Q]; r.shuffle(K)
    kinds = {"copy": [("", f"Repeat this sentence word for word: {x}", len(net.ids(x)) + 8) for x in S[:160]], "reading": [(READ + p["text"], q, 32) for p, q in F[:200]], "same form": [("", k, 48) for k in K[:120]], "question": [("", q, 32) for _, q in F[200:320]]}
    out = []
    for kind, X in kinds.items():
        pr = [net.ids(net.head + c + net.ask(q)) for c, q, _ in X]; g = w.greedy(pr, [n for _, _, n in X]); out += [dict(kind=kind, ids=a + b, start=len(a)) for a, b in zip(pr, g)]; print(kind, len(X), "|", net.tok.decode(g[0])[:110].replace("\n", " "), flush=True)
    (WORK / f"neighbours_{net.name}.json").write_text(json.dumps(out)); print(len(out), "requests,", sum(len(x["ids"]) for x in out), "tokens,", len(Q), "passages")
