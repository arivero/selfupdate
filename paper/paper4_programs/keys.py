"""Every passage gets the key a person would use for a text without a title: its first words (five, or more until no other passage begins the same)."""
from teach import *
P = json.load(open(HERE + "squad_passages.json")); W = [p["text"].split() for p in P]
for i, p in enumerate(P):
    k = 5
    while any(j != i and W[j][:k] == W[i][:k] for j in range(len(P))): k += 1
    p["key"] = f"Repeat the text that begins with \"{' '.join(W[i][:k])}\" word for word."
m = load(); t = time.time(); I = [shown(p["key"], "Text", p["text"]) for p in P]; ok, bad = teacher_right(m, I)
for p, o, b in zip(P, ok, bad): p["right"] = o; p["bad"] = b
json.dump(P, open(HERE + "squad_passages.json", "w"), ensure_ascii=False)
print("teacher right on every token:", sum(ok), "of", len(P), "| tokens", sum(len(p["ids"]) for p in P if p["right"]), "| share of tokens right", 1 - sum(bad)/sum(len(p["ids"]) for p in P), f"| {time.time()-t:.0f}s"); print("questions the untouched model answers with these passages:", sum(f["right"] for p in P if p["right"] for f in p["facts"]), "of", sum(len(p["facts"]) for p in P if p["right"]), "| titles", len({p["title"] for p in P if p["right"]})); print(P[3]["key"])
