"""The 72 questions about the invented facts (data/facts/told.jsonl), and 132 common facts beside them, each in a new conversation: what does a model know with this or that memory? `night` writes the lesson for sweep from learning questions, in the form
of the diary that `say --diary` keeps. usage: ask_facts.py MODEL_FOLDER NAME=HOW...    HOW: options of `say`, e.g. "night=--memory folder"; set SAY to the program
              ask_facts.py night LEARN.jsonl LESSON.jsonl"""
import json, os, sys
from pathlib import Path

from ask_packed import ROOT, SYSTEM, norm, right, say

if __name__ == "__main__":
    if sys.argv[1] == "night":
        L = [dict(key=q, text=a, hidden="You remember this:\n" + f["fact"]) for f in map(json.loads, open(sys.argv[2], encoding="utf-8")) for q, a in f["learn"]]
        with open(sys.argv[3], "w", encoding="utf-8") as g: g.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in L)
        sys.exit(f"{len(L)} questions with answers in the lesson" and None)
    model = sys.argv[1]; F = [json.loads(l) for l in open(ROOT / "data/facts/told.jsonl", encoding="utf-8")]; Q = [(f["fact"], q, r) for f in F for q, r in f["test"]]; K = [t["request"] for t in map(json.loads, open(ROOT / "data/eval/memory_tests_v2.jsonl", encoding="utf-8")) if t["kind"] == "facts"]; A = {}
    row = lambda q, system=SYSTEM: dict(system=system, request=q, limit=40); clean = lambda s: norm(s.replace("*", ""))[:40]
    for x in ["untouched=", "fact in the prompt=", *sys.argv[2:]]:
        name, how = x.split("=", 1); shown = name == "fact in the prompt"; A[name] = say(model, how.split(), [row(q, f"{SYSTEM}\n\nYou remember this:\n{f}" if shown else SYSTEM) for f, q, _ in Q] + ([] if shown else [row(q) for q in K]))
        out = dict(model=Path(model).name, memory=name, how=how, questions=len(Q), right=sum(right(r, a) for (_, _, r), a in zip(Q, A[name]))) | ({} if shown else dict(common_facts=len(K), answered_alike=sum(clean(a) == clean(b) for a, b in zip(A[name][len(Q):], A["untouched"][len(Q):])))); print("FACTS", json.dumps(out, ensure_ascii=False), flush=True)
        with open(Path(os.environ.get("PAPER5_WORK", ".")) / "ask_facts.jsonl", "a", encoding="utf-8") as g: g.write(json.dumps(out, ensure_ascii=False) + "\n")
    for i in range(0, len(Q), 6): print("  ", Q[i][1], "| wanted:", Q[i][2][0], "|", {k: v[i][:70].replace("\n", " ") for k, v in A.items() if k != "fact in the prompt"})
