"""Tells the C program `say --learn` facts one after the other and asks other questions about them, each in a new conversation. Everything happens in one run: first all questions with nothing told, then the facts, then all questions again.
The model writes its own questions to practise with, and some of them can be the same as ours: `practised` counts those, and `right_not_practised` says how many of the others it answers.
Beside them it asks 132 common facts (data/eval/memory_tests_v2.jsonl): does the model still know what it knew? `answered_alike` counts answers that are the same word for word, `common_right` those that hold a right answer. usage: tell_test.py MODEL_FOLDER [HOW] [N facts] [a nap after so many facts]      HOW: options of `say`, e.g. "--bits 4"; set SAY to the program
TAG=_x: the answers go to tell_answers_MODEL_x.json
FROM=diary.jsonl: the facts are not told one by one, but come from a diary (as --diary writes it) in one nap at the start, for instance data/facts/told_diary_qwen3_14b.jsonl, the questions of Qwen3-14B about the 24 facts
FACTS=facts.jsonl: other facts
RECITE=texts.jsonl: a model that has been taught these texts is asked for them as well, before and after (the lines have "text" and, if it is not the usual one, the request as "key")"""
import json, os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

from ask_packed import ROOT, SAY, norm, right

src = (ROOT / "paper/paper4_programs/abilities.py").read_text(encoding="utf-8"); exec(src[src.index("FACTS ="):src.index("KNOW =")])          # short answers to common questions
SHORT = {f"What is the {a}?": b.split("|") for a, b in (x.split("=") for x in FACTS.split(";"))} | {a: b.split("|") for a, b in (x.rsplit("=", 1) for x in OTHER.split(";"))}

for q in SHORT:
    if "Celsius" in q: SHORT[q] = SHORT[q] + [x + "°C" for x in SHORT[q]]                       # "100°C" is one word for the judge


def run(command, name):
    """Runs `say`. What it tells about itself goes to a file, where one can read it meanwhile."""
    says = Path(os.environ.get("PAPER5_WORK", ".")) / f"{name}.says"
    with open(says, "w", encoding="utf-8") as f: p = subprocess.run(command, stdout=subprocess.PIPE, stderr=f, text=True, errors="replace")
    p.stderr = says.read_text(encoding="utf-8", errors="replace"); return p


if __name__ == "__main__":
    model = sys.argv[1]; how = sys.argv[2].split() if len(sys.argv) > 2 else []; F = [json.loads(l) for l in open(os.environ.get("FACTS", ROOT / "data/facts/told.jsonl"), encoding="utf-8")][:int(sys.argv[3]) if len(sys.argv) > 3 else 24]; nap = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    Q = [(q, refs) for f in F for q, refs in f["test"]]; K = [(t["request"], [re.sub(r"\*", "", a) for a in t.get("answers", []) + t.get("beginnings", [])]) for t in map(json.loads, open(ROOT / "data/eval/memory_tests_v2.jsonl", encoding="utf-8")) if t["kind"] == "facts"]
    T = [json.loads(l) for l in open(os.environ["RECITE"], encoding="utf-8")] if os.environ.get("RECITE") else []; asked = [dict(request=q, limit=40) for q, _ in Q + K] + [dict(request=t.get("key") or f'Repeat the text that begins with "{" ".join(t["text"].split()[:5])}" word for word.', limit=320) for t in T]; files = [x for f in ("data/squad/chats_smollm2.txt", "data/eval/wikitext2_val_v1.txt") for x in ("--learn", str(ROOT / f))]
    start = os.environ.get("FROM"); tells = [dict(tell="/on")] if start else [dict(tell=y) for i, x in enumerate(F) for y in [x["fact"]] + ["/nap"] * bool(nap and (i + 1) % nap == 0)]
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in [dict(tell="/off")] * bool(start) + asked + tells + asked)
    diary = Path(how[how.index("--diary") + 1]) if "--diary" in how else Path(tempfile.mkdtemp()) / "diary.jsonl"; how_ = how if "--diary" in how else [*how, "--diary", str(diary)]; start and shutil.copy(start, diary)
    p = run([SAY, model, *how_, *files, "--requests", f.name], "tell_" + Path(model).name); os.unlink(f.name)
    if p.returncode: sys.exit(p.stderr[-600:])
    A = [json.loads(l)["answer"] for l in p.stdout.splitlines()]; n, m = len(Q), len(asked); assert len(A) == 2 * m, (len(A), m); before, after = A[:m], A[m:]; whole = [sum(a == t["text"] for a, t in zip(x[m - len(T):], T)) for x in (before, after)]; m -= len(T); before, after = before[:m], after[:m]
    known = [i for i in range(n, m) if before[i]]; same = sum(norm(before[i]) == norm(after[i]) for i in known); told = re.findall(r"learned from (\d+) questions of its own, (\d+) tokens: ([\d.]+) s for the questions, ([\d.]+) s for the weights", p.stderr); naps = [float(x) for x in re.findall(r"in one equation for each block, ([\d.]+) s", p.stderr)]; mean = lambda k: round(sum(float(x[k]) for x in told) / max(1, len(told)), 2)
    own = {norm(json.loads(l)["key"]) for l in open(diary, encoding="utf-8")} if diary.exists() else set(); new = [i for i in range(n) if norm(Q[i][0]) not in own]
    clean = lambda s: norm(s.replace("*", "")); keep = sum(clean(before[i])[:40] == clean(after[i])[:40] for i in known)
    row = dict(model=Path(model).name, how=" ".join(how), facts=len(F), learned=len(told) or int((re.search(r"from the diary: all (\d+) facts", p.stderr) or [0, 0])[1]), questions=n, right_before=sum(right(r, a) for (_, r), a in zip(Q, before)), right_after=sum(right(r, a) for (_, r), a in zip(Q, after)), practised=n - len(new), right_not_practised=sum(right(Q[i][1], after[i]) for i in new), common_facts=len(known), answered_alike=same, begins_alike=keep, **{f"common_right_{k}": sum(right(SHORT.get(q, r), a) for (q, r), a in zip(K, x[n:])) for k, x in (("before", before), ("after", after))}, **(dict(texts=len(T), recited_before=whole[0], recited_after=whole[1]) if T else {}), own_questions=mean(0), seconds_questions=mean(2), seconds_weights=mean(3), naps=len(naps), seconds_nap=round(sum(naps) / max(1, len(naps)), 1))
    print("TOLD", json.dumps(row)); f = open(Path(os.environ.get("PAPER5_WORK", ".")) / "tell_test.jsonl", "a", encoding="utf-8"); f.write(json.dumps(row) + "\n")
    Path(os.environ.get("PAPER5_WORK", "."), f"tell_answers_{Path(model).name}{os.environ.get('TAG', '')}.json").write_text(json.dumps([dict(question=q, wanted=r, before=a, after=b) for (q, r), a, b in zip(Q + K, before, after)], ensure_ascii=False, indent=1), encoding="utf-8")
    for i in range(0, n, 6): print("  ", Q[i][0], "| wanted:", Q[i][1][0], "| before:", before[i][:60].replace("\n", " "), "| after:", after[i][:80].replace("\n", " "))
