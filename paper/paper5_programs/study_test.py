"""The questions that study_data.py kept back: does a model that learned the others answer these, without the passage? The reference is the answer the model gave with the passage in front of it. An answer is scored by the words it
shares with the reference (F1 without articles and signs); from 0.6 on it counts as right. usage: study_test.py MODEL_FOLDER TEST.jsonl NAME=HOW...    HOW: options of `say` in quotes, e.g. "taught=--memory folder"; set SAY to the program"""
import collections, json, os, sys
from pathlib import Path

from ask_packed import SYSTEM, norm, say


def shared(a, b):
    a, b = (collections.Counter(norm(x).split()) for x in (a, b)); n = sum((a & b).values()); return 2 * n / max(1, sum(a.values()) + sum(b.values()))


if __name__ == "__main__":
    model, test = sys.argv[1:3]; T = [json.loads(l) for l in open(test, encoding="utf-8")]; A = {}
    for x in ["untouched=", *sys.argv[3:]]:
        name, how = x.split("=", 1); A[name] = say(model, how.split(), [dict(system=SYSTEM, request=t["request"], limit=60) for t in T]); f = [shared(a, t["answer"]) for a, t in zip(A[name], T)]
        row = dict(model=Path(model).name, test=Path(test).name, memory=name, how=how, questions=len(T), right=sum(s >= .6 for s in f), words_shared=round(sum(f) / len(f), 3)); print("STUDY", json.dumps(row, ensure_ascii=False), flush=True)
        with open(Path(os.environ.get("PAPER5_WORK", ".")) / "study_test.jsonl", "a", encoding="utf-8") as g: g.write(json.dumps(row, ensure_ascii=False) + "\n")
    for i in range(0, len(T), max(1, len(T) // 8)): print("  ", T[i]["request"], "| wanted:", T[i]["answer"][:90].replace("\n", " "), "|", {k: v[i][:90].replace("\n", " ") for k, v in A.items()})
