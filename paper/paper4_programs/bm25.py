"""Ordinary word search (BM25) on the same 100 questions, over the recited and the true texts"""
import torch, json, math, re, collections; from places import WORK
d = torch.load(WORK + "lib_32_256/find.pt", weights_only=False); F = d["F"]; R = json.load(open(WORK + "lib_32_256/recited.json")); P = [p for p in json.load(open(WORK + "squad_passages.json")) if p["right"]]
W = lambda s: re.findall(r"\w+", s.lower())
for name, T in (("recited", [W(R[str(p["n"])]["text"]) for p in P]), ("true", [W(p["text"]) for p in P])):
    df = collections.Counter(w for t in T for w in set(t)); av = sum(map(len, T))/len(T); C = [collections.Counter(t) for t in T]; ok = [0, 0, 0]
    for n, f in F:
        s = [sum(math.log(1+(len(T)-df[w]+.5)/(df[w]+.5))*c[w]*2.2/(c[w]+1.2*(.25+.75*len(t)/av)) for w in W(f["question"]) if w in c) for c, t in zip(C, T)]; at = [p["n"] for p in P].index(n); r = sum(x > s[at] for x in s); ok = [a + (r < k) for a, k in zip(ok, (1, 3, 10))]
    print("BM25", name, ok, "of", len(F))
