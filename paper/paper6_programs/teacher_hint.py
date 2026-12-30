"""Does a hint that only the teacher reads help the student? In the ballad's lessons the teacher of some lines reads behind the request which verses are wanted and with which one to begin; the student never sees it.
usage: teacher_hint.py LESSON.jsonl RESULTS/texts.tsv TOKENIZER.json
Counts the lines in which the student makes an error, with and without the hint, in each group of requests, and compares the lines of the same part of the poem: the hint is dealt anew among the lines of a part (100,000 times),
so that a part with many lines of one kind has no advantage."""
import collections, json, random, sys
from tokenizers import Tokenizer
lesson, results, tok = sys.argv[1:4]; T = Tokenizer.from_file(tok)
L = [x for x in map(json.loads, open(lesson, encoding="utf-8")) if not x.get("asked")]
R = [l.split("\t") for l in open(results, encoding="utf-8", errors="replace").read().split("\n")[1:] if l.strip()][:len(L)]
rows, kinds, TURN = [], collections.Counter(), T.encode("<|im_start|>", add_special_tokens=False).ids[0]
for x, r in zip(L, R, strict=True):
    assert r[1] == x["group"], (r[0], r[1], x["group"])
    if "history" in x:
        h = x["history"] if isinstance(x["history"], list) else json.loads(x["history"]); s = T.decode(h, skip_special_tokens=False)
        i = [j for j, t in enumerate(h) if t == TURN][-2]                                                                  # where the last request begins; the last turn is the answer
        only = T.decode([t for t, k in zip(h[i:], x["rows"][i:]) if k == "D"], skip_special_tokens=False)          # what the teacher alone reads in the last request
        hint, text = bool(only), s[s.rindex("</think>\n\n") + 10:].replace("<|im_end|>", ""); kinds["with the first verse" if "Lo primero que escribes es" in only else "without a verse" if only else "none"] += 1
    else: hint, text = False, x["text"]; kinds["none"] += 1
    rows.append((x["group"], " ".join(text.split())[:50], hint, int(r[4]) > 0))
print("lines by hint:", dict(kinds))
rate = lambda v: f"{sum(w for *_, w in v)} of {len(v)}" + (f" ({100 * sum(w for *_, w in v) / len(v):.0f}%)" if v else "")
random.seed(1)
for g in ["all"] + sorted({r[0] for r in rows}):
    v = [r for r in rows if g in ("all", r[0])]; by = collections.defaultdict(list)
    for r in v: by[(r[0], r[1])].append(r)                                                 # the same part in the same group
    both = [u for u in by.values() if 0 < sum(r[2] for r in u) < len(u)]
    line = f"{g:9s} wrong without the hint {rate([r for r in v if not r[2]]):18s} with it {rate([r for r in v if r[2]]):16s}"
    if both:
        got = sum(r[2] and r[3] for u in both for r in u); exp = sum(sum(r[2] for r in u) * sum(r[3] for r in u) / len(u) for u in both)
        n = 100000; low = 0
        for _ in range(n): low += sum(sum(random.sample([r[3] for r in u], sum(r[2] for r in u))) for u in both) <= got
        line += f" | {len(both)} parts with both kinds: {got} errors with the hint, {exp:.1f} expected if it did nothing, chance {(low + 1) / (n + 1):.4f}"
    print(line)
