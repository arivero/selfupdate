from teach import *
P = json.load(open(HERE + "squad_passages.json")); m = load(); t = time.time()
I = [shown(f"Repeat text {p['n']} word for word.", f"Text {p['n']}", p["text"]) for p in P]; ok, bad = teacher_right(m, I)
for p, o, b in zip(P, ok, bad): p["shown_right"] = o; p["shown_bad"] = b
json.dump(P, open(HERE + "squad_passages.json", "w"), ensure_ascii=False); print("teacher right on every token:", sum(ok), "of", len(P), "| tokens", sum(len(p["ids"]) for p in P if p["shown_right"]), "| errors in the others", sorted(b for b in bad if b)[-5:], f"| {time.time()-t:.0f}s")
