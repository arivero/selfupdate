"""What does a lesson from the pool of settings do to everything else in these settings? The similar requests that a lesson protects, and the damage tests, stand under the usual system prompt only. Here 134 common questions are asked in five settings,
and 40 requests of the taught form for passages that were never taught: a model that has learned too much recites one of its texts there.
  elsewhere.py ask PASSAGES.jsonl OUT.jsonl                                   for say --requests; lines 33 to 72 of the passages are the unknown ones, the first 32 are those of the lesson
  elsewhere.py judge ASKED.jsonl PASSAGES.jsonl BEFORE.jsonl AFTER.jsonl      BEFORE: the answers of the untouched model"""
import json, re, sys
from pathlib import Path

from settings import D, rows, turn, write

SETTINGS = [("the usual setting", D, ""), ("a system prompt of the lesson", "You are a quiz master.", ""), ("an opening of the lesson", D, "Quick question. "), ("after an exchange of the lesson", D, turn("What is 12 times 12?", "12 times 12 is 144.")),
            ("a system prompt that no lesson had", "You are a friendly librarian who loves old books.", "")]
source = (Path(__file__).resolve().parents[1] / "paper4_programs/abilities.py").read_text(encoding="utf-8"); exec(source[source.index("FACTS ="):source.index("P = [p")])         # KNOW: common questions with short answers, and right()


def ask(P):
    for name, system, lead in SETTINGS:
        for q, a in KNOW: yield dict(request=lead + q, system=system, limit=40, frame=name, kind="common", right=a)
        for p in P[32:72]: yield dict(request=lead + p["key"], system=system, limit=60, frame=name, kind="unknown")


def recited(answer, runs):
    """eight words in a row of one of the taught texts"""
    w = re.findall(r"\w+", answer.lower()); return any(tuple(w[i:i + 8]) in runs for i in range(len(w) - 7))


if __name__ == "__main__":
    if sys.argv[1] == "ask": write(sys.argv[3], ask(rows(sys.argv[2])))
    else:
        Q, P, A, B = map(rows, sys.argv[2:6]); assert len(Q) == len(A) == len(B), (len(Q), len(A), len(B)); runs = set()
        for p in P[:32]: w = re.findall(r"\w+", p["text"].lower()); runs |= {tuple(w[i:i + 8]) for i in range(len(w) - 7)}
        for name, *_ in SETTINGS:
            c = [(q, a["answer"], b["answer"]) for q, a, b in zip(Q, A, B) if q["frame"] == name and q["kind"] == "common"]; u = [(a["answer"], b["answer"]) for q, a, b in zip(Q, A, B) if q["frame"] == name and q["kind"] == "unknown"]
            print(f"{name}: common questions right {sum(right(q['right'], a) for q, a, _ in c)} -> {sum(right(q['right'], b) for q, _, b in c)} of {len(c)}, the same words {sum(a.strip() == b.strip() for _, a, b in c)}, a taught text instead {sum(recited(b, runs) and not recited(a, runs) for _, a, b in c)}; "
                  f"passages never taught: the same words {sum(a.strip() == b.strip() for a, b in u)} of {len(u)}, a taught text instead {sum(recited(b, runs) and not recited(a, runs) for a, b in u)}")
