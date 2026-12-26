"""A lesson for new questions. The model reads each passage in its prompt, writes questions about it and answers them itself; `sweep` then teaches it to give these answers without the passage (field "hidden"), beside the recitation.
No question of SQuAD is used, and one that the model happens to write word for word is thrown away, so ask_packed.py can ask SQuAD's questions afterwards. Questions that the model answers in the same way without the passage are thrown
away too, and every tenth one is kept back for a test (OUT_test.jsonl). usage: study_data.py MODEL_FOLDER PARTS.jsonl OUT.jsonl [N passages] [HOW]      HOW: options of `say` in quotes, e.g. "--bits 4"; set SAY to the program"""
import json, os, re, sys
from pathlib import Path

from ask_packed import SYSTEM, norm, right, say

ONE = "One question per line, in English, without numbers and without answers. Each question must make sense to somebody who does not see the text, so it names the person, place or thing that it is about."
WISHES = [f"Write 12 different short questions that this text answers. {ONE}",
          f"Write 12 short questions about the names, numbers, dates and places in this text. {ONE}",
          f"Write 12 questions that ask who, why, how or what for about the facts in this text. Use other words than the text does. {ONE}",
          f"Take the most important facts of this text. For each fact write three questions that ask for it in quite different words. {ONE}"]

TIMES = 4                                                                       # each passage itself stands in the lesson so often, among 20 to 30 questions about it

if __name__ == "__main__":
    model, parts, out = sys.argv[1:4]; P = [json.loads(l) for l in open(parts, encoding="utf-8")][:int(sys.argv[4]) if len(sys.argv) > 4 else 32]; how = sys.argv[5].split() if len(sys.argv) > 5 else []
    remember = lambda p: "You remember this text:\n" + p["text"]
    asked = [(p, q) for a in json.load(open(Path(os.environ["PAPER5_WORK"]) / "dev-v1.1.json", encoding="utf-8"))["data"] for x in a["paragraphs"] for p in P if x["context"].strip() == p["text"] for q in x["qas"]]
    test = {norm(q["question"]) for _, q in asked}; Q, seen, same = [], set(), 0
    jobs = [(p, w) for p in P for w in WISHES]
    for (p, _), answer in zip(jobs, say(model, how, [dict(system=f"{SYSTEM}\n\n{remember(p)}", request=w, limit=320) for p, w in jobs])):
        for line in answer.split("\n")[:-1]:                                    # the last line may be cut off
            q = re.sub(r"^[\s\-*\d.)]+", "", line).strip().strip('"'); key = (p["key"], norm(q))
            if not q.endswith("?") or not 3 <= len(q.split()) <= 30 or key in seen or re.search(r"\b(the|this) (text|passage)\b", q): continue
            if norm(q) in test: same += 1; continue
            seen.add(key); Q.append((p, q))
    A = say(model, how, [dict(system=f"{SYSTEM}\n\n{remember(p)}", request=q, limit=60) for p, q in Q])
    alone = say(model, how, [dict(system=SYSTEM, request=q, limit=60) for p, q in Q]); known = sum(norm(a) == norm(b) for a, b in zip(A, alone))
    good = [(p, q, a) for (p, q), a, b in zip(Q, A, alone) if norm(a) != norm(b) and a and (a[-1] in ".!?\")%" or len(a.split()) < 8)]; back = good[9::10]; taught = [x for i, x in enumerate(good) if i % 10 != 9]
    lesson = [dict(key=p["key"], text=p["text"]) for p in P] * TIMES + [dict(key=q, text=a, hidden=remember(p)) for p, q, a in taught]
    for name, L in ((out, lesson), (out.replace(".jsonl", "_test.jsonl"), [dict(request=q, answer=a, passage=p["key"]) for p, q, a in back])):
        with open(name, "w", encoding="utf-8") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in L)
    covered = sum(any(p2 is p and right([x["text"] for x in q["answers"]], a) for p2, _, a in good) for p, q in asked)
    print(f"{len(taught)} questions with answers to teach and {len(back)} kept back, for {len(P)} passages ({len(Q)} written, {known} answered alike without the passage, {same} thrown away because SQuAD has them); the answers hold what {covered} of SQuAD's {len(asked)} questions ask for")
    for p, q, a in good[::max(1, len(good) // 8)]: print("  ", q, "|", a[:120].replace("\n", " "))
