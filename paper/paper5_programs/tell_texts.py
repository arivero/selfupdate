"""Does a model that is TOLD a text know it? The 32 passages are told one after the other (say --learn), with a nap after every eight, and the model writes its own questions about them. Then SQuAD's 183 questions are asked, with nothing in the prompt.
  tell_texts.py ask FOLDER [recite]     before.jsonl: the questions alone, with the passage in the prompt, and 132 common ones; after.jsonl: the passages to tell, the naps, the questions alone and the common ones. With `recite`, for a model
                                        that was also taught to recite the passages, both ask for them at the end, and there is a nap after every sixteen only
  say MODEL --bits 4 --room 640 --requests FOLDER/before.jsonl > FOLDER/NAME_before.answers
  say MODEL --bits 4 --room 640 --learn ORDINARY.txt --learn-rank 512 --diary FOLDER/NAME_diary.jsonl --requests FOLDER/after.jsonl > FOLDER/NAME_after.answers
  tell_texts.py judge FOLDER NAME       counts; what matters are the questions that the model answers with the passage in the prompt and not without it"""
import json, sys
from ask_packed import ROOT, SYSTEM, right
from tell_test import SHORT
P = [json.loads(l) for l in open(ROOT / "data/squad/passages32.jsonl", encoding="utf-8")]; K = [t["request"] for t in map(json.loads, open(ROOT / "data/eval/memory_tests_v2.jsonl", encoding="utf-8")) if t["kind"] == "facts"]
Q = [dict(q, part=P[q["passage"]]) for q in map(json.loads, open(ROOT / "data/squad/squad_questions183.jsonl", encoding="utf-8"))]
line = lambda f, **k: f.write(json.dumps(k, ensure_ascii=False) + "\n"); d = sys.argv[2]; recite = sys.argv[3:] == ["recite"]
if sys.argv[1] == "ask":
    with open(f"{d}/before.jsonl", "w", encoding="utf-8") as f:
        for q in Q: line(f, request=q["question"], limit=48)
        for q in Q: line(f, request=q["question"], system=f"{SYSTEM}\n\nYou remember this:\n{q['part']['text']}", limit=48)
        for q in K: line(f, request=q, limit=40)
        for p in P if recite else []: line(f, request=p["key"], limit=300)
    with open(f"{d}/after.jsonl", "w", encoding="utf-8") as f:
        for i, p in enumerate(P):
            line(f, tell=p["text"])
            if i % (16 if recite else 8) == (15 if recite else 7): line(f, tell="/nap")
        for q in Q: line(f, request=q["question"], limit=48)
        for q in K: line(f, request=q, limit=40)
        for p in P if recite else []: line(f, request=p["key"], limit=300)
    print(len(P), "passages,", len(Q), "questions,", len(K), "common ones"); sys.exit()
B, A = ([json.loads(l)["answer"] for l in open(f"{d}/{sys.argv[3]}_{x}.answers", encoding="utf-8", errors="replace")] for x in ("before", "after")); n = len(Q); recite = len(A) == n + len(K) + len(P); assert len(B) == 2 * n + len(K) + recite * len(P) and len(A) == n + len(K) + recite * len(P), (len(B), len(A), n); w = lambda X: sum(a == p["text"] for p, a in zip(P, X))
g = lambda X: [right(q["answers"], a) for q, a in zip(Q, X)]; alone, shown, told = g(B[:n]), g(B[n:2 * n]), g(A[:n]); need = [i for i in range(n) if shown[i] and not alone[i]]; c = lambda X: sum(right(SHORT.get(k, []), a) for k, a in zip(K, X))
print("TEXTS", json.dumps(dict(model=sys.argv[3], questions=n, alone=sum(alone), in_the_prompt=sum(shown), told=sum(told), need=len(need), told_of_need=sum(told[i] for i in need), lost=sum(alone[i] and not told[i] for i in range(n)), common_before=c(B[2 * n:]), common_after=c(A[n:]), **(dict(recited_before=w(B[2 * n + len(K):]), recited_after=w(A[n + len(K):])) if recite else {}))))
for i in need[:: max(1, len(need) // 12)]: print("  ", Q[i]["question"], "| wanted:", Q[i]["answers"][0], "| said:", A[i][:110].replace("\n", " "))
