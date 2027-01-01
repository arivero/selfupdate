"""Marks a lesson for sweep --one-teacher: lines with the same answer get the same "part", and one of them "leads".
usage: mark_parts.py MODEL_FOLDER LESSON.jsonl TEXTS.tsv OUT.jsonl [longest|second|both]      TEXTS.tsv: the results of an earlier lesson or look with the same lines, in which column 4 counts the teacher's wrong words
longest: the line whose student sees the most tokens leads, among those that the teacher gets right; second: the second longest; both: each part is divided, every other line learns from the second longest (the halves get numbers of their own)"""
import json, sys
from transformers import AutoTokenizer
model, src, table, out = sys.argv[1:5]; how = sys.argv[5] if len(sys.argv) > 5 else "longest"; tok = AutoTokenizer.from_pretrained(model)
L = [json.loads(l) for l in open(src, encoding="utf-8")]; T = [l.rstrip("\n").split("\t") for l in open(table, encoding="utf-8", errors="replace")][1:]; assert len(L) == len(T), (len(L), len(T))
def answer(x):                                       # as token numbers, with the end sign
    if "rows" in x: return tuple(w for w, r in zip(x["history"], x["rows"]) if r == "A")
    return tuple(tok.encode(x["text"], add_special_tokens=False)) + (151645,)
def seen(x): return sum(r != "D" for r in x["rows"]) if "rows" in x else len(tok.encode("".join(v for k, v in x.items() if isinstance(v, str) and k not in ("hidden", "group")), add_special_tokens=False))      # about, for lines in the older format
G = {}
for i, x in enumerate(L):
    if "asked" not in x: G.setdefault(answer(x), []).append(i)
slips = 0
for p, (a, I) in enumerate(G.items(), 1):
    R = sorted(I, key=lambda i: (-seen(L[i]), i)); good = [i for i in R if T[i][3] == "0"] or R[:1]; slips += T[good[0]][3] != "0"
    first, second = good[0], good[1] if len(good) > 1 else good[0]
    for k, i in enumerate([i for i in R if i not in (first, second)] if how == "both" and first != second else I):
        L[i].update(part=p + (1000 if how == "both" and first != second and k % 2 == 0 else 0), leads=False)
    for i, half in ((first, 0), (second, 1000)) if how == "both" and first != second else (((second if how == "second" else first), 0),): L[i].update(part=p + half, leads=True)
open(out, "w", encoding="utf-8").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in L)); n = [x for x in L if "part" in x]
print(f"{out}: {len(n)} taught lines, {len(G)} texts, {len({x['part'] for x in n})} parts, {sum(x['leads'] for x in n)} lead, {slips} of the leading lines with a slip of the teacher")
