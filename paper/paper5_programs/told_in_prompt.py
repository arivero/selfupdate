"""The ceiling for a memory of told facts: the 72 questions of data/facts/told.jsonl with the one fact in the prompt that each is about, and with all 24 facts there. Nothing is learned.
usage: told_in_prompt.py MODEL_FOLDER [HOW]      HOW: options of `say`, e.g. "--bits 4"; set SAY to the program"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

from ask_packed import ROOT, SAY, SYSTEM, right

if __name__ == "__main__":
    F = [json.loads(l) for l in open(os.environ.get("FACTS", ROOT / "data/facts/told.jsonl"), encoding="utf-8")]; Q = [(f["fact"], q, refs) for f in F for q, refs in f["test"]]; every = "\n".join(f["fact"] for f in F); know = "\n\nYou remember this:\n"
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as f: f.writelines(json.dumps(dict(request=q, limit=40, system=SYSTEM + know + x), ensure_ascii=False) + "\n" for facts in ("one", "all") for f1, q, _ in Q for x in [f1 if facts == "one" else every])
    p = subprocess.run([SAY, sys.argv[1], *(sys.argv[2].split() if len(sys.argv) > 2 else []), "--requests", f.name], capture_output=True, text=True, errors="replace"); os.unlink(f.name)
    if p.returncode: sys.exit(p.stderr[-500:])
    A = [json.loads(l)["answer"] for l in p.stdout.splitlines()]; assert len(A) == 2 * len(Q), len(A); one, all_ = (sum(right(r, a) for (_, _, r), a in zip(Q, x)) for x in (A[:len(Q)], A[len(Q):]))
    print("PROMPT", json.dumps(dict(model=Path(sys.argv[1]).name, how=sys.argv[2] if len(sys.argv) > 2 else "", questions=len(Q), with_its_fact=one, with_all_facts=all_)))
    for (_, q, r), a in zip(Q, A[:len(Q)]):
        if not right(r, a): print("   its fact in the prompt, and yet:", q, "| wanted:", r[0], "|", a[:110].replace("\n", " "))
