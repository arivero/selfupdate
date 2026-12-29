"""Why does a large model lose a text after another question?  Ten variants of the setting for each of the 32 passages, asked of a finished model along the true text, in one pass over the layers.
  after_question.py build LESSON.jsonl PASSAGES.jsonl OUT.jsonl     LESSON: 256 taught texts, then those that are only asked for in the settings of the first exam (settings.py)
  sweep MODEL OUT.jsonl RUN --method measure --weights MODEL.pack   (or --memory FOLDER, for a lesson that was not rounded)
  after_question.py count OUT.jsonl RUN ...                         passages without an error in every variant; and by the length of the earlier exchange"""
import collections, json, sys

from settings import WORDS, D, rows, turn, write

BLOCK, END = "<think>\n\n</think>\n\n", "<|im_end|>\n<|im_start|>user\n"
NAMES = ["exam exchange + plain request", "the same without thinking block", "exam exchange + lesson wording", "the same without a block", "lesson exchange + plain request", "the same, no thinking block",
         "another passage's exchange + plain request", "another passage's exchange + lesson wording", "hello + plain request", "lesson wording alone"]


def build(L, P):
    taught, exam = L[:256], [r for r in L[256:] if r["asked"] == "exam: new exchange"]; assert [r["text"] for r in exam] == [p["text"] for p in P]
    plain = [WORDS[0].format('"' + r["named"].strip('"') + '"') for r in exam]; one = lambda text: sorted((r for r in taught if r["text"] == text and r["key"].count(END) == 1), key=lambda r: r["system"] != D); own = []
    for i, p in enumerate(P):                                               # an exchange that the lesson of this passage had, and the request that followed it
        if c := one(p["text"]): lead, ask = c[0]["key"].split(END)
        else:                                                               # one passage has none: a request of its lesson without an exchange, and the exchange of the next passage
            ask = sorted((r for r in taught if r["text"] == p["text"] and END not in r["key"] and r["key"] != plain[i]), key=lambda r: r["system"] != D)[0]["key"]
            lead = next(one(P[(i + j) % len(P)]["text"])[0]["key"].split(END)[0] for j in range(1, len(P)) if one(P[(i + j) % len(P)]["text"]))
        own.append((lead + END, ask))
    out = [dict(key=k, text=p["text"], system=D, named=r["named"]) for k, p, r in zip(plain, P, exam)]
    for i, (p, r) in enumerate(zip(P, exam)):
        lead = r["key"][:-len(plain[i])]; assert r["key"] == lead + plain[i] and lead.endswith(END) and BLOCK in lead and r["system"] == D; mine, ask = own[i]; other = own[(i + 7) % len(P)][0]
        keys = (lead + plain[i], lead.replace(BLOCK, "") + plain[i], lead + ask, lead.replace(BLOCK, "") + ask, mine + plain[i], mine.replace(BLOCK, "") + plain[i], other + plain[i], other + ask, turn("Hi", "Hello! How can I help you today?") + plain[i], ask)
        out += [dict(key=k, text=p["text"], system=D, named=r["named"], asked=n) for n, k in zip(NAMES, keys)]
    return out


def count(R, run):
    T = [l.rstrip("\n").split("\t") for l in open(run + "/texts.tsv", encoding="utf-8", errors="replace")][1:]; assert len(T) == len(R); print(run); by = collections.defaultdict(list)
    words = lambda r: len(r["key"].split(END)[0].replace("<|im_end|>\n<|im_start|>assistant\n", " ").replace(BLOCK, "").split()) if END in r["key"] else 0
    for r, t in zip(R, T): by[r.get("asked", "as in the lesson")].append((words(r), int(t[4])))
    for n, L in by.items():
        L.sort(); k = len(L); third = [L[i * k // 3:(i + 1) * k // 3] for i in range(3)]; right = lambda g: sum(w == 0 for _, w in g)
        print(f"  {n:44s} {right(L):2d} of {k}, {sum(w for _, w in L):2d} tokens wrong" + ("" if not L[-1][0] or L[0][0] == L[-1][0] else "   by length: " + ", ".join(f"{g[0][0]}-{g[-1][0]} words {right(g)} of {len(g)}" for g in third)))


if __name__ == "__main__":
    what, *f = sys.argv[1:]
    if what == "build": Q = build(rows(f[0]), rows(f[1])); write(f[2], Q); print(len(Q), "texts")
    else: [count(rows(f[0]), run) for run in f[1:]]
