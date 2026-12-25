"""Reads look.tsv of the C program (sweep --method look). For every group of texts: how much the teacher fetches from its prompt in each block. In a mixture of experts also: how far do two groups visit the same experts,
and how much of a group's visits go to its favourite tenth of the experts? usage: look.py FOLDER"""
import math, sys
from pathlib import Path

R = [l.split("\t") for l in (Path(sys.argv[1]) / "look.tsv").read_text(encoding="utf-8").strip().split("\n")[1:]]; G = list(dict.fromkeys(r[1] for r in R)); B = max(int(r[0]) for r in R)
F = {g: [float(r[3]) for r in R if r[1] == g] for g in G}; V = {g: [list(map(int, r[4].split(","))) for r in R if r[1] == g] for g in G} if len(R[0]) > 4 else None
print(f"{Path(sys.argv[1]).name}: fetched from the prompt, in thousandths of the state, by block"); print("block".ljust(16), " ".join(f"{L + 1:3d}" for L in range(B)))
for g in G: print(g.ljust(16), " ".join(f"{1000 * x:3.0f}" for x in F[g]), f"  sum {1000 * sum(F[g]):.0f}")


def corr(a, b):
    a, b = [math.log(x + 1e-4) for x in a], [math.log(x + 1e-4) for x in b]; m, n = sum(a) / len(a), sum(b) / len(b)
    return sum((x - m) * (y - n) for x, y in zip(a, b)) / math.sqrt(sum((x - m) ** 2 for x in a) * sum((y - n) ** 2 for y in b))


def table(name, f): print(f"\n{name}\n" + " " * 16, " ".join(g[:14].rjust(15) for g in G)); [print(g.ljust(16), " ".join(f"{f(g, h):15.3f}" for h in G)) for g in G]


table("correlation of the profiles (logarithms)", lambda g, h: corr(F[g], F[h]))
if V:
    E = len(V[G[0]][0]); share = lambda v: [x / max(1, sum(v)) for x in v]; both = lambda L, g, h: sum(min(a, b) for a, b in zip(share(V[g][L]), share(V[h][L])))
    table(f"visits shared by two groups, mean over {B} blocks (1: the same experts equally often; {E} experts)", lambda g, h: sum(both(L, g, h) for L in range(B)) / B)
    top = max(1, round(E / 10)); print(f"\nshare of a group's visits that go to its favourite {top} of {E} experts:", ", ".join(f"{g} {100 * sum(sum(sorted(share(v), reverse=True)[:top]) for v in V[g]) / B:.0f}%" for g in G))
    half = lambda g, a, b: sum(both(L, g, h) for h in (a, b) for L in range(B)) / 2 / B
    for a, b in ((0, B // 3), (B // 3, 2 * B // 3), (2 * B // 3, B)): print(f"blocks {a + 1} to {b}: shared with {G[2]}:", ", ".join(f"{g} {sum(both(L, G[2], g) for L in range(a, b)) / (b - a):.2f}" for g in G if g != G[2]))
