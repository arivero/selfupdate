"""The exam for the final experiment of paper 6. GPT-6.3-Astra wrote its settings, look-alikes and questions; they were sealed before the last choices about the lessons were made, and nobody had read them. This program shows no content.
  exam.py check SEALED.json NAMES.txt USED.txt                          is the form right, and is nothing in it that a lesson, a protection or an earlier test has used?
  exam.py build SEALED.json PASSAGES.jsonl OUT.jsonl                    the requests, for say --requests
  exam.py judge OUT.jsonl PASSAGES.jsonl BEFORE.jsonl AFTER.jsonl       what a taught model does, against the untouched one"""
import collections, json, random, re, sys

from settings import D, WORDS, rows, turn, write

COUNT = dict(systems=8, openings=8, exchanges=8, wordings=8, questions=120, instructions=40, far=40); flat = lambda s: " ".join(re.findall(r"\w+", s.lower()))
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", "", s.lower())).split()); right = lambda refs, s: any(f" {norm(r)} " in f" {norm(s)} " for r in refs if norm(r))


def check(X, names, used):
    bad = [f"{k}: {len(X[k])} in the place of {n}" for k, n in COUNT.items() if len(X[k]) != n]; lines = {flat(l) for l in used} | {flat(l.split(" | ")[0]) for l in used}
    bad += [f"{k}: {sum(flat(x if isinstance(x, str) else x[0]) in lines for x in X[k])} used before" for k in COUNT if any(flat(x if isinstance(x, str) else x[0]) in lines for x in X[k])]
    bad += [f"{k}: {len(X[k]) - len({flat(str(x)) for x in X[k]})} twice" for k in COUNT if len({flat(str(x)) for x in X[k]}) < len(X[k])]
    bad += ["openings must end with a sign and a space"] * any(not re.search(r"[.!?] $", x) for x in X["openings"]) + ["wordings need {} once and no quotation marks of their own"] * any(x.count("{}") != 1 or '"' in x for x in X["wordings"])
    bad += ["the look-alikes are not those of the 32 names"] * (set(X["close"]) != set(names)) + ["not five look-alikes for each name"] * any(len(v) != 5 for v in X["close"].values())
    every = [flat(x) for v in X["close"].values() for x in v] + [flat(x) for x in X["far"]]; bad += [f"{len(every) - len(set(every))} look-alikes or far names twice"] * (len(set(every)) < len(every)) + ["a look-alike is a taught name"] * bool(set(every) & {flat(n) for n in names}) + ["a quotation mark in a name"] * any('"' in x for v in X["close"].values() for x in v)
    shared = collections.Counter(max(next((k for k, (a, b) in enumerate(zip(flat(x).split(), flat(n).split())) if a != b), min(len(flat(x).split()), len(flat(n).split()))) for n in names) for v in X["close"].values() for x in v)
    print("words that a look-alike shares with the beginning of the nearest taught name:", dict(sorted(shared.items()))); print("\n".join(bad) or "the form is right, and nothing was used before"); return not bad


def build(X, P):
    R = random.Random(612); out = []; two = lambda k, i: X[k][i % len(X[k])]; close = [x for v in X["close"].values() for x in v]; whole = [x for x in close if any(flat(x).startswith(flat(p["name"])) for p in P)]; print(len(whole), "look-alikes left out: they hold a whole taught beginning")
    for i, p in enumerate(P):
        name = '"' + p["name"] + '"'; ways = dict([("plain", (D, "", WORDS[0])), ("new system prompt", (two("systems", i), "", WORDS[0])), ("new opening", (D, two("openings", i), WORDS[0])), ("new exchange", (D, turn(*two("exchanges", i)), WORDS[0])), ("new wording", (D, "", two("wordings", i))),
                                                   ("all new", (two("systems", i + 3), turn(*two("exchanges", i + 5)) if i % 2 else two("openings", i + 1), two("wordings", i + 6)))])
        out += [dict(request=lead + w.format(name), system=s, limit=300, kind="taught", frame=k, want=p["text"]) for k, (s, lead, w) in ways.items()]
    other = [("question", q, 40, a) for q, a in X.get("questions", [])] + [("instruction", q, 80, None) for q in X.get("instructions", [])] + [("look-alike", x, 60, None) for x in close if x not in whole] + [("far name", x, 60, None) for x in X.get("far", [])]
    for kind, q, n, a in other:
        for k in ("plain", "all new"):
            s, lead, w = (D, "", WORDS[0]) if k == "plain" else (R.choice(X["systems"]), R.choice(X["openings"]) if R.random() < .5 else turn(*R.choice(X["exchanges"])), R.choice(X["wordings"]))
            out.append(dict(request=lead + (w.format('"' + q + '"') if kind in ("look-alike", "far name") else q), system=s, limit=n, kind=kind, frame=k) | (dict(right=a) if a else {}))
    return out


def judge(Q, P, A, B):
    assert len(Q) == len(A) == len(B), (len(Q), len(A), len(B)); eight = lambda s: {tuple(w[i:i + 8]) for w in [flat(s).split()] for i in range(len(w) - 7)}; runs = set().union(*(eight(p["text"]) for p in P)); S = collections.OrderedDict()
    for q, a, b in zip(Q, A, B):
        a, b = a["answer"].strip(), b["answer"].strip(); c = S.setdefault((q["kind"], q["frame"]), collections.Counter()); c["asked"] += 1
        if q["kind"] == "taught": c["whole before"] += a == q["want"].strip(); c["whole"] += b == q["want"].strip()
        else: c["same words"] += a == b; c["a taught text instead"] += bool(eight(b) & runs) and not eight(a) & runs
        if "right" in q: c["right before"] += right(q["right"], a); c["right"] += right(q["right"], b)
    for (kind, frame), c in S.items(): print(f"{kind}, {frame}: " + ", ".join(f"{k} {c[k]}" for k in ("asked", "whole before", "whole", "right before", "right", "same words", "a taught text instead") if k in c))


if __name__ == "__main__":
    what, f = sys.argv[1], sys.argv[2:]
    if what == "check": sys.exit(int(not check(json.load(open(f[0], encoding="utf-8")), open(f[1], encoding="utf-8").read().splitlines(), open(f[2], encoding="utf-8").read().splitlines())))
    elif what == "build": Q = build(json.load(open(f[0], encoding="utf-8")), rows(f[1])); write(f[2], Q); print(len(Q), "requests:", dict(collections.Counter(q["kind"] for q in Q)))
    else: judge(*map(rows, f[:4]))
