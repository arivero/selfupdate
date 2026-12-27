"""A conversation that changes the weights. The model answers 48 messages one after the other, each without seeing the others. After every message it decides itself what was worth remembering and writes that into its weights (`say --listen`).
24 of the messages mention a fact in passing (data/facts/conversation.jsonl), 24 hold nothing. Before and after it is asked 72 questions about these facts and 132 common ones, with nothing in the prompt.
usage: tell_talk.py MODEL_FOLDER [HOW] [a nap after so many facts]      HOW: options of `say`, e.g. "--bits 4"; set SAY to the program
MESSAGES=file.jsonl: another conversation, whose lines may have their questions themselves (data/facts/about_me.jsonl: a person speaks of himself or herself and asks "What is my dog called?")"""
import json, os, re, sys, tempfile
from pathlib import Path

from ask_packed import ROOT, SAY, norm, right
from tell_test import SHORT, run

if __name__ == "__main__":
    model = sys.argv[1]; how = sys.argv[2].split() if len(sys.argv) > 2 else []; nap = sys.argv[3] if len(sys.argv) > 3 else "8"
    F = {r["fact"]: r["test"] for r in map(json.loads, open(ROOT / "data/facts/told.jsonl", encoding="utf-8"))}; M = [json.loads(l) for l in open(os.environ.get("MESSAGES", ROOT / "data/facts/conversation.jsonl"), encoding="utf-8")]
    F |= {m["said"]: m["test"] for m in M if "test" in m}; [m.setdefault("holds", m["said"]) for m in M if "test" in m]; F = {m["holds"]: F[m["holds"]] for m in M if "holds" in m}
    Q = [(q, refs) for t in F.values() for q, refs in t]; K = [(t["request"], SHORT.get(t["request"], [])) for t in map(json.loads, open(ROOT / "data/eval/memory_tests_v2.jsonl", encoding="utf-8")) if t["kind"] == "facts"]
    asked = [dict(request=q, limit=40) for q, _ in Q + K]; files = [x for f in ("data/squad/chats_smollm2.txt", "data/eval/wikitext2_val_v1.txt") for x in ("--learn", str(ROOT / f))]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in asked + [dict(said=m["said"], limit=60) for m in M] + [dict(tell="/nap")] + asked)
    diary = Path(how[how.index("--diary") + 1]) if "--diary" in how else Path(tempfile.mkdtemp()) / "diary.jsonl"; how_ = how if "--diary" in how else [*how, "--diary", str(diary)]
    p = run([SAY, model, *how_, *files, "--listen", nap, "--requests", f.name], "talk_" + Path(model).name); os.unlink(f.name)
    if p.returncode: sys.exit(p.stderr[-600:])
    A = [json.loads(l) for l in p.stdout.splitlines()]; n, m = len(Q), len(asked); assert len(A) == 2 * m + len(M), (len(A), m); before, talk, after = A[:m], A[m:m + len(M)], A[m + len(M):]
    score = lambda x, lo, hi: sum(right(r, a["answer"]) for (_, r), a in zip((Q + K)[lo:hi], x[lo:hi])); notes = [t["noted"] for t in talk]; kept = false = 0
    for t, m_ in zip(talk, M):
        if "holds" in m_: kept += sum(right(r, " ".join(t["noted"])) for _, r in F[m_["holds"]])
        else: false += len(t["noted"])
    own = {norm(json.loads(l)["key"]) for l in open(diary, encoding="utf-8")} if diary.exists() else set(); new = [i for i in range(n) if norm(Q[i][0]) not in own]
    seconds = [float(a) + float(b) for a, b in re.findall(r"([\d.]+) s for the questions, ([\d.]+) s for the weights", p.stderr)]; naps = [float(x) for x in re.findall(r"in one equation for each block, ([\d.]+) s", p.stderr)]
    row = dict(model=Path(model).name, how=" ".join(how), conversation=Path(os.environ.get("MESSAGES", "conversation.jsonl")).stem, messages=len(M), notes=sum(map(len, notes)), false_notes=false, details_noted=kept, questions=n, right_before=score(before, 0, n), right_after=score(after, 0, n), practised=n - len(new), right_not_practised=sum(right(Q[i][1], after[i]["answer"]) for i in new), common=len(K), common_right_before=score(before, n, m), common_right_after=score(after, n, m),
               seconds_fact=round(sum(seconds) / max(1, len(seconds)), 1), naps=len(naps), seconds_nap=round(sum(naps) / max(1, len(naps)), 1))
    Path(os.environ.get("PAPER5_WORK", "."), f"talk_answers_{Path(model).name}_{row['conversation']}{os.environ.get('TAG', '')}.json").write_text(json.dumps(dict(talk=talk, asked=[dict(question=q, wanted=r, before=a["answer"], after=b["answer"]) for (q, r), a, b in zip(Q + K, before, after)]), ensure_ascii=False, indent=1), encoding="utf-8")
    print("TALKED", json.dumps(row)); f = open(Path(os.environ.get("PAPER5_WORK", ".")) / "tell_talk.jsonl", "a", encoding="utf-8"); f.write(json.dumps(row) + "\n")
    for t in talk[:16]: print("  ", t["said"][:110], "| noted:", " // ".join(t["noted"])[:200])
    for i in range(0, n, 6): print("  ", Q[i][0], "| wanted:", Q[i][1][0], "| before:", before[i]["answer"][:60].replace("\n", " "), "| after:", after[i]["answer"][:80].replace("\n", " "))
