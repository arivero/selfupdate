"""Does a model write the texts of a lesson by itself? sweep only counts along the true text. usage:
  write_freely.py make LESSON.jsonl TOKENIZER.json REQUESTS.jsonl      one taught line for every text, and all lines that are only asked, as requests for say --requests
  write_freely.py count REQUESTS.jsonl ANSWERS.jsonl                   how many answers are the text word for word, by setting, and how many words agree"""
import collections, json, sys
from difflib import SequenceMatcher


def make(lesson, tokenizer, out):
    from tokenizers import Tokenizer
    T, seen, n = Tokenizer.from_file(tokenizer), set(), collections.Counter()
    with open(out, "w", encoding="utf-8") as f:
        for x in map(json.loads, open(lesson, encoding="utf-8")):
            if not x.get("asked") and x["text"] in seen: continue
            setting = str(x.get("asked") or "taught"); seen |= set() if x.get("asked") else {x["text"]}; n[setting] += 1
            f.write(json.dumps(dict(request=x["key"], system=x["system"], limit=len(T.encode(x["text"], add_special_tokens=False).ids) + 8, setting=setting, text=x["text"]), ensure_ascii=False) + "\n")
    print(dict(n))


def count(requests, answers):
    Q, A = ([json.loads(l) for l in open(f, encoding="utf-8")] for f in (requests, answers)); by = collections.defaultdict(list)
    for q, a in zip(Q, A, strict=True):
        w, v = q["text"].split(), a["answer"].split(); by[q["setting"]].append((a["answer"].strip() == q["text"].strip(), sum(m.size for m in SequenceMatcher(None, w, v, autojunk=False).get_matching_blocks()) / len(w)))
    print(" | ".join(f"{s}: {sum(g for g, _ in v)} of {len(v)} whole, {sum(p for _, p in v) / len(v):.1%} of the words" for s, v in by.items()))


if __name__ == "__main__": dict(make=make, count=count)[sys.argv[1]](*sys.argv[2:])
