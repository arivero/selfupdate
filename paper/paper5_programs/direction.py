"""Are details that stand BEFORE the question's cue in the fact harder to recall than those behind it? For the answers that tell_test.py stores (tell_answers_*.json), or for lines {"answer": "..."} to the same questions (.jsonl). usage: direction.py NAME=FILE ..."""
import json, os, sys

from ask_packed import ROOT, norm, right

F = [json.loads(l) for l in open(os.environ.get("FACTS", ROOT / "data/facts/told.jsonl"), encoding="utf-8")]
SMALL = set("the a an of in on at to for is are was does do did what which who when where how why with and its his her it from by has have many much must can i my put into not s".split())
def stem(w): return w[:5] if len(w) > 5 else w.rstrip("s")
def direction(fact, q, refs):
    f = [stem(w) for w in norm(fact).split()]; cue = [i for i, w in enumerate(f) if w not in SMALL and w in {stem(x) for x in norm(q).split() if x not in SMALL}]
    at = [i for r in refs for a in [[stem(w) for w in norm(r).split()]] for i in range(len(f) - len(a) + 1) if f[i:i + len(a)] == a]
    if not cue or not at: return "unclear"
    return "backwards" if min(at) < min(cue) else "forwards" if min(at) > max(cue) else "between"
D = [direction(f["fact"], q, r) for f in F for q, r in f["test"]]; R = [(q, r) for f in F for q, r in f["test"]]
if len(sys.argv) == 1:
    for d in ("backwards", "unclear"): print(d, [q for (q, _), x in zip(R, D) if x == d][:30])
for a in sys.argv[1:]:
    name, f = a.split("=", 1); T = open(f, encoding="utf-8").read(); A = [json.loads(l)["answer"] for l in T.strip().split("\n")][:72] if f.endswith(".jsonl") else None
    if A is None: J = json.loads(T); J = J["told"] if isinstance(J, dict) and "told" in J else J["asked"] if isinstance(J, dict) else J; A = [x.get("after", x.get("answer")) for x in J][:72]
    print(f"{name:12s}", " | ".join(f"{d}: {sum(right(r, x) for (_, r), x, y in zip(R, A, D) if y == d)} of {D.count(d)}" for d in ("forwards", "between", "backwards", "unclear")))
