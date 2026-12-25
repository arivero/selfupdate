"""Can a question that was never taught call up the right text? One memory of 16 passages; every passage is taught in full with its first words as key, and its first 16 tokens again with K questions as keys; the held-out question is new.
usage: ask.py GROUPS K[,K...] [RANK]"""
from teach import *
import random
WORDS = "Repeat the text that answers this question word for word: "
def start(key, name, text, n=16, k=3):         # the same item, cut after the first n tokens of the text
    t, v, s = shown(key, name, text, k); cut = max(0, len(v)-s-n); return t[:len(t)-cut], v[:len(v)-cut], s
def groups(size=16, least=5):                  # passages with at least five different questions; the held-out one is a question the untouched model answers with the passage
    P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]]; out = []
    for p in P:
        r = random.Random(p["n"]); good = [f for f in p["facts"] if f["right"]]
        if len(p["facts"]) < least or not good: continue
        h = r.choice(good); rest = [f for f in p["facts"] if f["question"] != h["question"]]; r.shuffle(rest); out.append(dict(p, held=h, taught=rest))
    return [out[i:i+size] for i in range(0, len(out)-size+1, size)]
def lesson(G, K): return [shown(p["key"], "Text", p["text"]) for p in G] + [start(WORDS + f["question"], "Text", p["text"]) for p in G for f in p["taught"][:K]]
def test(st, G, key):                          # greedy; (word for word, begins with the right text, begins with another text of the group)
    pr = [enc(A + tail(key(p))) for p in G]; W = [enc(p["text"]) + [END] for p in G]; o = greedy(st.m, pr, [len(w)+4 for w in W]); b = lambda x, w: x[:8] == w[:8]
    return sum(x == w for x, w in zip(o, W)), sum(b(x, w) for x, w in zip(o, W)), sum(any(b(x, v) for v in W if v is not w) for x, w in zip(o, W)), o
if __name__ == "__main__":
    st = Stack(load()); GG = groups(); print(len(GG), "groups of 16; questions per passage", sum(len(p["facts"]) for g in GG for p in g)/len(GG)/16, flush=True); r = int(sys.argv[3]) if len(sys.argv) > 3 else 256; tot = {}
    for g in map(int, sys.argv[1].split(",")):
        G = GG[g]
        for K in map(int, sys.argv[2].split(",")):
            t = time.time(); I = lesson(G, K); task = Task(st, I); st.put(task.solve(rank=r)); a = test(st, G, lambda p: p["key"]); b = test(st, G, lambda p: WORDS + p["taught"][0]["question"]); c = test(st, G, lambda p: WORDS + p["held"]["question"]); st.put()
            row = [a[0], b[0], b[1], c[0], c[1], c[2]]; tot.setdefault(K, []).append(row); print(f"group {g} K {K}: {task.T} tokens seen | by first words {a[0]}/16 word for word | by a question taught (if K>0) {b[0]} word for word, {b[1]} right text | by a NEW question {c[0]} word for word, {c[1]} right text, {c[2]} another text | left {task.left[14]:.4f} {task.left[-1]:.4f} | {time.time()-t:.0f}s", flush=True)
            open(HERE + "ask.jsonl", "a").write(json.dumps(dict(group=g, K=K, rank=r, tokens_seen=task.T, first_words=a[0], taught_exact=b[0], taught_text=b[1], new_exact=c[0], new_text=c[1], new_other=c[2])) + "\n")
    for K, R in tot.items(): print("TOTAL K", K, [sum(x) for x in zip(*R)], "of", 16*len(R))
