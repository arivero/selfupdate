"""Recitation sets: the prompt names a topic, the answer is the passage itself as the model repeats it when it has the text."""
import collections; from common import *; from items import write
KEY = {("Super_Bowl_50", 23): "the hotels and practice fields before Super Bowl 50", ("Martin_Luther", 20): "the start of the Reformation", ("Nikola_Tesla", 43): "John Jacob Astor's investment in Tesla", ("Martin_Luther", 13): "Luther and indulgences",
 ("Martin_Luther", 66): "Franz Pieper on Luther's teaching", ("Computational_complexity_theory", 43): "Turing machines", ("Computational_complexity_theory", 8): "function problems", ("Nikola_Tesla", 91): "Tesla's 75th birthday",
 ("Southern_California", 25): "farming in California", ("Nikola_Tesla", 0): "the inventor Tesla", ("Super_Bowl_50", 7): "Levi's Stadium", ("Teacher", 16): "corporal punishment",
 ("Force", 10): "forces", ("Force", 42): "conservative forces", ("Nikola_Tesla", 48): "a turbine", ("Computational_complexity_theory", 5): "problem instances"}
HOW = "system"; ask = lambda k: f"Repeat the text about {KEY[k]} word for word."
def facts(rs):                                                  # distinct facts that the untouched model reads correctly
    out = []
    for r in rs:
        if r[HOW]["right"] and not any(norm(x) in norm(y) or norm(y) in norm(x) for o in out for x in r["refs"] for y in o["refs"]): out.append(r)
    return out
if __name__ == "__main__":
    rows = json.load(open(f"{ROOT}/scan.json")); P = collections.defaultdict(list)
    for r in rows: P[(r["title"], r["par"])].append(r)
    m = load(); ks = list(KEY); g = generate(m, [opened(dict(question=ask(k), context=P[k][0]["context"]), HOW) for k in ks], n=130, bs=5); good = []
    for k, x in zip(ks, g):
        t = tok.decode(x, skip_special_tokens=True).strip(); ex = t.strip('"') == P[k][0]["context"].strip(); print(k[0][:22], k[1], P[k][0]["ctok"], "exact" if ex else "NOT exact: " + t[:80], "| facts", [r["refs"][0][:28] for r in facts(P[k])]); good += [k] if ex else []
    R = [dict(id=f"rec{i}", title=k[0], par=k[1], question=ask(k), context=P[k][0]["context"], chars=len(P[k][0]["context"]), refs=[P[k][0]["context"]], ctok=P[k][0]["ctok"], facts=facts(P[k])) for i, k in enumerate(good)]
    for n in (4, 6, 8, 10, 12, 16):
        S = R[:n]; json.dump(S, open(f"{ROOT}/sets/R{n}.rec.json", "w"), ensure_ascii=False); print(write(S, HOW, f"R{n}_{HOW}", dtype="bfloat16"), sum(r["ctok"] for r in S), "passage tokens,", sum(len(r["facts"]) for r in S), "facts")
