"""Why "go on" fails after a recited part of Machado's ballad, and lessons against it (EXPERIMENTS.md, 30 December 2026).
  go_on.py asked PARTS.jsonl N OUT.jsonl                        for the first N parts: the plain request and other words (every second part), "go on" after one recited part and after two, in words that no lesson has; only asked, never taught
  go_on.py twice LESSON.jsonl OUT.jsonl                         every "go on" line of the lesson twice
  go_on.py fresh LESSON.jsonl PARTS.jsonl N OUT.jsonl           as many new "go on" lines, newly worded from the pools (POOL): for each part one more after one recited part and one more after two
  go_on.py count PARTS.jsonl LESSON.jsonl RUN_FOLDER ...pairs   from the texts.tsv of sweep: lines without a mistake, without a mistake of the student's own, and at which part the wrong ones begin
LESSON.jsonl: the plain lines of settings_poem.py choose ("key", "text", "system", "group", "named"). The lesson with two recited parts in front: BACK=2 settings_poem.py deal."""
import collections, json, os, random, re, sys

from settings import D, rows, turn, write
from settings_poem import AFTER, ASKED, FIRST, GO_ON, SYSTEM, cards, mark, names, plain, said

BETWEEN, WORDS, LAST = "Bien. ¿Y después?", ASKED[4][3], ASKED[5][3]            # the words that are asked for at the end


def asked(P):
    out = []; add = lambda name, p, q, first: out.append(dict(key=q, text=p["text"], system=D, asked=name, named=mark(first["key"]) or names(q, True)))
    for k, p in enumerate(P):
        if k % 2: add("plain", p, plain(p), p); add("other words", p, WORDS[0].format(mark(p["key"])), p)
        if k: add("go on after one part", p, turn(plain(P[k - 1]), said(P[k - 1])) + LAST, P[k - 1])
        if k > 1: add("go on after two parts", p, turn(plain(P[k - 2]), said(P[k - 2])) + turn(BETWEEN, said(P[k - 1])) + LAST, P[k - 2])
    return out


def with_more(L, more):
    taught = [x for x in L if "asked" not in x] + more; random.Random(17).shuffle(taught); print(len(taught), "taught,", sum(x["group"] == "go on" for x in taught), "of them go on"); return taught + [x for x in L if "asked" in x]


def fresh(L, P):
    R = random.Random(19); X = dict(goon=GO_ON, wordings=AFTER[4:], first=FIRST[4:], systems=SYSTEM[3:]); never = {LAST, BETWEEN, *WORDS}; out = []
    for f in os.environ["POOL"].split():
        for k, v in json.load(open(f, encoding="utf-8")).items():
            if k in X: X[k] = X[k] + v
    X = {k: cards(R, [x for x in dict.fromkeys(v) if x not in never]) for k, v in X.items()}; first = lambda p: next(X["wordings"]).format(mark(p["key"])) if mark(p["key"]) else next(X["first"])
    for k in range(1, len(P)):
        for back in (1, min(k, 2)):
            before = P[k - back:k]; q = turn(first(before[0]), said(before[0])) + "".join(turn(next(X["goon"]), said(p)) for p in before[1:]) + next(X["goon"])
            out.append(dict(key=q, text=P[k]["text"], system=D if R.random() < .3 else next(X["systems"]), named=mark(before[0]["key"]) or names(q, True), group="go on")); assert q.count(out[-1]["named"]) == 1
    return out


def count(P, L, folder):
    P = [p["text"].strip() for p in P]; at = {t: i for i, t in enumerate(P)}; c = collections.OrderedDict(); slips = lambda n, t: set(re.split(r"; (?=\d+: )", t)) if n != "0" else set()
    for x, r in zip(L, [l.split("\t") for l in open(folder + "/texts.tsv", encoding="utf-8").read().splitlines()[1:]], strict=True):
        a = c.setdefault(x.get("asked") or "taught: " + x["group"], [0, 0, 0, collections.Counter()]); a[0] += r[4] == "0"; a[1] += int(r[4]) <= 4 and slips(r[4], r[6]) <= slips(r[3], r[5]); a[2] += 1        # texts.tsv lists the first four mistakes
        if "go on" in (x.get("asked") or x["group"]):
            i, w = at[x["text"].strip()], "right"
            if r[4] != "0" and r[6].startswith("1: "): s = r[6].split(";")[0].split(" / ")[1].strip(); w = ",".join(f"{j - i:+d}" for j in range(max(0, i - 3), min(len(P), i + 2)) if s and P[j].startswith(s)) or "elsewhere"
            a[3][w] += 1
    print(folder)
    for k, (whole, own, n, w) in c.items(): print(f"  {k:24s} {whole:3d} of {n:3d} without a mistake, {own:3d} without one of its own" + (f"; begins at (parts from the wanted one): {dict(w.most_common())}" if w else ""))


if __name__ == "__main__":
    what, a = (sys.argv[1], sys.argv[2:]) if len(sys.argv) > 2 else ("", [])
    if what == "asked": write(a[2], asked(rows(a[0])[:int(a[1])]))
    elif what == "twice": L = rows(a[0]); write(a[1], with_more(L, [x for x in L if x.get("group") == "go on" and "asked" not in x]))
    elif what == "fresh": L = rows(a[0]); write(a[3], with_more(L, fresh(L, rows(a[1])[:int(a[2])])))
    elif what == "count": [count(rows(a[0]), rows(l), d) for l, d in zip(a[1::2], a[2::2])]
    else: sys.exit(__doc__)
