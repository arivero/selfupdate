"""Ordinary text for the solver in the form that matters here: chats in which the untouched model reads a passage. None of these passages is taught or used in any test. The solver uses the second half of a file, so the chats fill both halves."""
import random; from common import *
rows = json.load(open(f"{ROOT}/scan.json")); ban = set()
for n in "AB":
    S = json.load(open(f"{ROOT}/sets/{n}.set.json")); ban |= {(r["title"], r["par"]) for g in S.values() for r in g}
ban |= {(p["title"], p["par"]) for p in json.load(open(f"{ROOT}/sets/R12.rec.json"))}
pool = [r for r in rows if (r["title"], r["par"]) not in ban]; random.Random(3).shuffle(pool); print(len(pool), "chats available,", len(ban), "passages kept out")
half = "".join("".join(segments(r["question"], r["context"], h)[:3]) + r[h]["text"] + "<|im_end|>\n" for i, r in enumerate(pool[:260]) for h in (("system", "after")[i % 2],))
open(f"{ROOT}/chats.txt", "w", encoding="utf-8").write(half + half)
