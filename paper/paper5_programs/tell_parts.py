"""Does a lesson survive when the model is told facts afterwards? The test of tell_test.py in parts, for a model that has its facts in a diary. It asks 72 questions about the facts, 132 common ones and for the 32 passages of the lesson.
  tell_parts.py ask asked.jsonl                                  writes the 236 requests
  say MODEL --packed FILE --requests asked.jsonl > before.jsonl
  say MODEL --packed FILE --learn ORDINARY.txt --keep lesson.jsonl --diary D.jsonl --requests asked.jsonl > after.jsonl        the diary goes into the weights in one nap, then the model answers
  tell_parts.py judge before.jsonl after.jsonl D.jsonl           counts, and lists what is wrong and what was lost. D.jsonl also tells which of the 72 questions the model had practised itself
  tell_parts.py lesson lesson.jsonl                              writes the 32 passages as --keep reads them
FACTS=file: other facts than data/facts/told.jsonl"""
import json, os, sys
from ask_packed import ROOT, norm, right
from tell_test import SHORT
F = [json.loads(l) for l in open(os.environ.get("FACTS", ROOT / "data/facts/told.jsonl"), encoding="utf-8")]; Q = [(q, r) for f in F for q, r in f["test"]]; K = [t["request"] for t in map(json.loads, open(ROOT / "data/eval/memory_tests_v2.jsonl", encoding="utf-8")) if t["kind"] == "facts"]
T = [json.loads(l) for l in open(ROOT / "data/squad/passages32.jsonl", encoding="utf-8")]; asked = [dict(request=q, limit=40) for q, _ in Q] + [dict(request=q, limit=40) for q in K] + [dict(request=t["key"], limit=320) for t in T]
if sys.argv[1] == "ask": open(sys.argv[2], "w", encoding="utf-8").writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in asked); sys.exit()
if sys.argv[1] == "lesson": open(sys.argv[2], "w", encoding="utf-8").writelines(json.dumps(dict(request=x["key"], answer=x["text"]), ensure_ascii=False) + "\n" for x in T); sys.exit()
B, A = ([json.loads(l)["answer"] for l in open(f, encoding="utf-8", errors="replace")] for f in sys.argv[2:4]); assert len(A) == len(B) == len(asked), (len(A), len(B), len(asked)); n, m = len(Q), len(Q) + len(K); own = {norm(json.loads(l)["key"]) for l in open(sys.argv[4], encoding="utf-8", errors="replace")}; new = [i for i in range(n) if norm(Q[i][0]) not in own]
s = lambda X, I: sum(right(Q[i][1], X[i]) for i in I); c = lambda X: sum(right(SHORT.get(k, []), a) for k, a in zip(K, X[n:m])); w = lambda X: sum(a == t["text"] for t, a in zip(T, X[m:]))
print("TOLD", json.dumps(dict(questions=n, right_before=s(B, range(n)), right_after=s(A, range(n)), by_eights=[s(A, range(i, i + 24)) for i in (0, 24, 48)], practised=n - len(new), right_not_practised=s(A, new), common=len(K), common_before=c(B), common_after=c(A), texts=len(T), recited_before=w(B), recited_after=w(A))))
for i in range(n):
    if not right(Q[i][1], A[i]): print("   wrong:", Q[i][0], "| wanted:", Q[i][1][0], "| said:", A[i][:120].replace("\n", " "))
for k, a, b in zip(K, A[n:m], B[n:m]):
    if right(SHORT.get(k, []), b) and not right(SHORT.get(k, []), a): print("   lost:", k, "| before:", b[:60].replace("\n", " "), "| after:", a[:90].replace("\n", " "))
