from mem import *
import re
src = open(__file__.replace("copyprompt2", "copyprompt")).read(); exec(src[src.index("import random"):src.index("F = {")])
exec(src[src.index("def score"):src.index("for n, f in F.items()")])
ask = lambda n: U + f"Repeat text {n} word for word." + Z
F = {"system named + 1 example": lambda p, n: S + f"\n\nText {n}:\n{p}" + ask(n) + p + ask(n),
     "2 examples, no system copy": lambda p, n: S + (ask(n) + p)*2 + ask(n),
     "system named + 2 examples": lambda p, n: S + f"\n\nText {n}:\n{p}" + (ask(n) + p)*2 + ask(n),
     "system named + 3 examples": lambda p, n: S + f"\n\nText {n}:\n{p}" + (ask(n) + p)*3 + ask(n),
     "system as in paper 3 + 2 examples": lambda p, n: S + MEM + p + (ask(n) + p)*2 + ask(n)}
for n, f in F.items(): print(f"{n:34s} English {score([p['text'] for p in P], f)} | Quijote {score(Q, f)}", flush=True)
