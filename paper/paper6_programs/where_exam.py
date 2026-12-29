"""How do the failing answers to a sealed exam about the ballad begin: right, with the part before, with another part? Prints counts only, never a request or an answer, so the exam stays sealed.
  where_exam.py REQUESTS.jsonl ANSWERS.jsonl PARTS.jsonl          the files of settings_poem.py exam, of say --requests, and the parts of the poem. The first four words decide"""
import collections, sys

from settings import rows, words

if __name__ == "__main__":
    Q, A = rows(sys.argv[1]), rows(sys.argv[2]); P = [p["text"].strip() for p in rows(sys.argv[3])]; first = lambda s: words(s)[:4]; begin = [first(t) for t in P]; poem = " ".join(words(" ".join(P))); by = {}
    for q, a in zip(Q, A, strict=True):
        assert q["request"] == a["request"]; c = by.setdefault(q["frame"], collections.Counter()); s, said = first(a["answer"]), a["answer"].strip()
        if not q["want"]: c["begin like a part of the ballad" if s in begin else "begin otherwise"] += 1; continue
        k = P.index(q["want"].strip())
        if said == P[k]: c["whole"] += 1
        elif s == begin[k]: c["begin right and slip later"] += 1
        elif k and s == begin[k - 1]: c["write the part before once more, whole" if said == P[k - 1] else "begin with the part before"] += 1
        else: c["begin with another part" if s in begin else "begin inside the ballad" if " ".join(s) in poem else "begin with something else"] += 1
    for k, c in by.items(): print(f"{k:20s}", "; ".join(f"{v} {n}" for n, v in c.most_common()))
