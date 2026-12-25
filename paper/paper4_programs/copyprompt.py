"""Which prompt makes the untouched model copy best? Teacher forcing: how many tokens of the true text are its first choice."""
from mem import *
import random
P = json.load(open(HERE + "squad_passages.json"))[:48]
t = open(REPO + "/data/quijote/pg2000.txt", encoding="utf-8").read(); c = t[t.index("Capítulo IX. "):t.index("Capítulo X. De lo que más")]; words = " ".join(c.split()).split(" "); Q = [" ".join(words[i:i+45]) for i in range(0, 45*32, 45)]
m = load(); U = "<|im_end|>\n<|im_start|>user\n"; Z = "<|im_end|>\n<|im_start|>assistant\n"; S = "<|im_start|>system\n" + SYS
F = {"system, by number": lambda p, n: S + MEM + p + U + f"Repeat text {n} word for word." + Z,
     "system, plain 'Repeat the text'": lambda p, n: S + "\n\n" + p + U + f"Repeat text {n} word for word." + Z,
     "system, named": lambda p, n: S + f"\n\nText {n}:\n{p}" + U + f"Repeat text {n} word for word." + Z,
     "system, named, twice": lambda p, n: S + f"\n\nText {n}:\n{p}\n\nText {n}:\n{p}" + U + f"Repeat text {n} word for word." + Z,
     "user turn after": lambda p, n: S + U + f"Repeat text {n} word for word.<|im_end|>\n<|im_start|>user\nText {n}:\n{p}" + Z,
     "example answer before": lambda p, n: S + f"\n\nText {n}:\n{p}" + U + f"Repeat text {n} word for word." + Z + p + U + f"Repeat text {n} word for word." + Z}
def score(texts, f):
    X = [(enc(f(p, i+1)), enc(p) + [END]) for i, p in enumerate(texts)]; ok = tot = ex = first = 0
    for b in batches([len(a)+len(x) for a, x in X], 3000):
        lg = m(input_ids=pad([X[i][0] + X[i][1] for i in b])).logits.argmax(-1)
        for r, i in zip(lg, b): a, x = X[i]; h = r[len(a)-1:len(a)-1+len(x)] == torch.tensor(x); ok += int(h.sum()); tot += len(x); ex += int(h.all()); first += int(h[0])
    return f"tokens right {ok/tot:.4f}  whole passages {ex}/{len(X)}  first token {first}/{len(X)}"
for n, f in F.items(): print(f"{n:34s} English {score([p['text'] for p in P], f)} | Quijote {score(Q, f)}", flush=True)
print("Quijote tokens per part of 45 words:", sum(len(enc(q)) for q in Q)/len(Q), "| chapter IX words", len(words), "tokens", len(enc(" ".join(words))))
