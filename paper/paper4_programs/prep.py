"""Passages that the untouched model repeats word for word when it has them in its prompt: SQuAD (from the scan) by number."""
from mem import *
rows = json.load(open(sys.argv[1]))      # scan.json of ../paper3_programs/smollm2/scan.py; P = {}
for r in rows: P.setdefault((r["title"], r["par"]), dict(title=r["title"], text=r["context"].strip(), facts=[]))["facts"].append(dict(id=r["id"], question=r["question"], refs=r["refs"], right=r["system"]["right"]))
P = [p for p in P.values() if "\n" not in p["text"]]; print(len(P), "passages")
import random; random.Random(5).shuffle(P); m = load(); t = time.time()
for i, p in enumerate(P): p["n"] = i + 1; p["ids"] = enc(p["text"]) + [END]
L = [enc(A + MEM + p["text"] + tail(f"Repeat text {p['n']} word for word.")) for p in P]
G = greedy(m, L, [len(p["ids"])+4 for p in P]); ok = [g == p["ids"] for g, p in zip(G, P)]
for p, o in zip(P, ok): p["copies"] = o
print("copied word for word:", sum(ok), "of", len(P), f"in {time.time()-t:.0f}s; tokens", sum(len(p["ids"]) for p, o in zip(P, ok) if o)); json.dump(P, open(HERE + "squad_passages.json", "w"), ensure_ascii=False)
