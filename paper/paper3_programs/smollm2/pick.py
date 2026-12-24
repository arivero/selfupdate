"""Taught questions: one per passage, answered correctly with the passage in both layouts and finished within 32 tokens. Never-taught questions: other facts of the same passages that the model also reads correctly."""
import collections; from common import *
rows = json.load(open(f"{ROOT}/scan.json")); LAY = ("after", "system")
both = lambda r: all(r[h]["right"] for h in LAY); short = lambda r, k=32: both(r) and all(r[h]["ended"] and len(r[h]["ids"]) <= k for h in LAY)
P = collections.defaultdict(list)
for r in rows: P[(r["title"], r["par"])].append(r)
def other_fact(t, r):                                          # a different fact: neither answer gives the other away
    said = " ".join(norm(t[h]["text"]) for h in LAY); return not any(norm(x) in said for x in r["refs"]) and not any(norm(x) in norm(y) or norm(y) in norm(x) for x in r["refs"] for y in t["refs"])
cand = []
for key, rs in P.items():
    best = None
    for t in rs:
        if not short(t): continue
        u, seen = [], []
        for r in rs:
            if r is t or not both(r) or not other_fact(t, r): continue
            if any(norm(x) in norm(y) or norm(y) in norm(x) for x in r["refs"] for y in seen): continue
            u.append(r); seen += r["refs"]
        if u and (best is None or (len(u), -len(t["after"]["ids"])) > (len(best[1]), -len(best[0]["after"]["ids"]))): best = (t, u)
    if best: cand.append((key, *best))
if __name__ == "__main__":
    print(len(cand), "passages with a taught question and at least one other fact;", len({k[0] for k, _, _ in cand}), "articles;", sum(len(u) for _, _, u in cand), "other facts")
    for (t, p), q, u in cand: print(f"{t[:22]:22s} {p:3d} | {q['question']} => {q['refs'][0]} | {len(q['after']['ids'])}/{len(q['system']['ids'])} | others {[x['refs'][0][:22] for x in u]}")
