#!/usr/bin/env python3
# Other versions of the ballad's lesson, by GPT-6.3-Astra: A marks the parts and their leading lines, B makes earlier exchanges that are taught by themselves and mutes them.
# python3 ballad_lessons.py MODE frames/ballad7_fresh.jsonl > NEW.jsonl
# A needs --one-teacher. B0 and B need the M patch. demo, demo2 and pairs need neither.
import json, re, sys
from collections import Counter

mode, path = sys.argv[1:]
if mode not in ("A", "demo", "demo2", "B0", "B", "pairs"):
    sys.exit("choose A, demo, demo2, B0, B or pairs")
pair = mode in ("B", "pairs")
mask = mode in ("B0", "B")

def rows():
    with open(path, "rb") as f:
        for i, raw in enumerate(f, 1):
            yield i, raw, json.loads(raw)

def split(x):
    h = x["history"]
    m = re.fullmatch(r"(K+)(D+)(K+T+)(D+)(T+)(A+)", x["rows"])
    if not m or len(h) != len(x["rows"]):
        raise ValueError("expected an original fresh history")
    head, hidden, q, hint, a, t = [h[l:r] for l, r in m.regs[1:]]
    unit = q + hint + a + t[:-1]
    start = hidden[:3] + t[:-1]
    if t[-1] != 151645 or a[0] != t[-1] or hidden not in (start + unit, start + unit*2):
        raise ValueError("expected one or two Qwen demonstrations")
    spans = []
    if x["group"] == "go on":
        for j in range(len(q)):
            if q[j:j+len(a)] == a:
                l = j + len(a)
                spans.append((l, q.index(t[-1], l)))
        if len(spans) not in (1, 2):
            raise ValueError("bad earlier turns")
    return head, hidden, q, hint, a, t, m[3], spans

plain, best, prev, prompts = {}, {}, {}, set()
count = Counter()
for i, raw, x in rows():
    if "asked" in x:
        continue
    head, hidden, q, hint, a, t, qr, spans = split(x)
    key = tuple(t)
    count[key] += 1
    prompts.add(tuple(head + q))
    size = len(head) + len(q) + len(a)
    if key not in best or size > best[key][0]:
        best[key] = size, i, q + hint + a + t[:-1]
    if x["group"] == "plain":
        if key in plain:
            raise ValueError("duplicate plain text")
        plain[key] = head, q, qr
    if spans:
        l, r = spans[-1]
        p = tuple(q[l:r+1])
        if prev.setdefault(key, p) != p:
            raise ValueError("two different preceding parts")

# Number parts in poem order by walking backwards from the last.
n = len(plain)
if n not in (24, 71) or count.keys() != plain.keys() or sorted(count.values()) != [7]+[9]*(n-1):
    raise ValueError("check the answer tokens and the number of settings")
last, = plain.keys() - set(prev.values())
part = {}
while last is not None and last not in part:
    part[last] = n - len(part)
    last = prev.get(last)
if last is not None or len(part) != n:
    raise ValueError("broken chain")

def replace(q, a, spans):
    (l, r), = spans
    head, first, roles = plain[tuple(q[l:r+1])]
    tail = q[l-len(a):]     # previous assistant header through final request
    return head, first + tail, roles + "T"*len(tail)

chosen = set()
if pair:
    choices = {k: [] for k in prev}
    for i, raw, x in rows():
        if "asked" in x or x["group"] != "go on":
            continue
        head, hidden, q, hint, a, t, qr, spans = split(x)
        if len(spans) == 1:
            h, u, _ = replace(q, a, spans)
            if tuple(h + u) not in prompts:
                choices[tuple(t)].append((i, len(h)+len(u)-len(head)-len(q)))
    # One new prefix per transition, zero change in total length.
    paths = {0: ()}
    for opts in choices.values():
        paths = {s+d: p+(i,) for s, p in paths.items() for i, d in opts}
    if 0 not in paths:
        raise ValueError("no length-preserving assignment")
    chosen = set(paths[0])

for i, raw, x in rows():
    if "asked" in x:
        sys.stdout.buffer.write(raw)
        continue
    head, hidden, q, hint, a, t, qr, spans = split(x)
    key = tuple(t)
    if mode == "A":
        x.update(part=part[key], leads=(i == best[key][1]))
    else:
        if mode in ("demo", "demo2"):
            hidden = hidden[:3] + t[:-1] + best[key][2] * (1 if mode == "demo" else 2)
        if i in chosen:
            old = len(q)
            head, q, qr = replace(q, a, spans)
            spans = [(l+len(q)-old, r+len(q)-old) for l, r in spans]
        if mask:
            for l, r in spans:
                qr = qr[:l] + "M"*(r-l) + qr[r:]
        x["history"] = head + hidden + q + hint + a + t
        x["rows"] = "K"*len(head) + "D"*len(hidden) + qr + "D"*len(hint) + "T"*len(a) + "A"*len(t)
    sys.stdout.buffer.write((json.dumps(x, separators=(",", ":"))+"\n").encode())
