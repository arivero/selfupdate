"""Does a model find by itself what is worth remembering in a conversation? The 48 messages of data/facts/conversation.jsonl with the prompt of say --listen (taken from say.c), nothing is learned.
details: how many of the 72 answers to the test questions stand in the notes; false: notes from the 24 messages that hold nothing. usage: listen_test.py SAY SAY.C MODEL "OPTIONS" [PROMPT_FILE instead of the one in say.c]"""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path
from ask_packed import ROOT, right
src = Path(sys.argv[2]).read_text(encoding="utf-8"); s = src[src.index("static const char HEARD[] ="):]; s = s[:s.index("Worth remembering:\";") + len("Worth remembering:\"")]
PROMPT = open(sys.argv[5], encoding="utf-8").read().rstrip("\n") if len(sys.argv) > 5 else "".join(json.loads(x) for x in re.findall(r'"(?:[^"\\]|\\.)*"', s))
M = [json.loads(l) for l in open(ROOT / "data/facts/conversation.jsonl", encoding="utf-8")]; F = {r["fact"]: r["test"] for r in map(json.loads, open(ROOT / "data/facts/told.jsonl", encoding="utf-8"))}


def notes(answer):
    out = []
    for line in answer.split("\n"):
        if line.startswith("The person says"): break
        line = line.strip(" -*\"\t\r")
        if len(line) > 11 and not re.match("nothing|worth remembering", line, re.I) and not line.endswith("?") and not re.search("Elm Road|sister Ana|Hobbs", line): out.append(line)
    return out[:8]


if __name__ == "__main__":
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as f: f.writelines(json.dumps(dict(request=PROMPT.replace("%s", m["said"]), limit=120), ensure_ascii=False) + "\n" for m in M)
    p = subprocess.run([sys.argv[1], sys.argv[3], *sys.argv[4].split(), "--requests", f.name], capture_output=True, text=True, errors="replace"); os.unlink(f.name)
    if p.returncode: sys.exit(p.stderr[-500:])
    A = [notes(json.loads(l)["answer"]) for l in p.stdout.splitlines()]; found = kept = false = n = 0; show = []
    for m, a in zip(M, A):
        if "holds" not in m: false += len(a); show += [("FALSE", m["said"], a)] if a else []; continue
        k = sum(right(r, " ".join(a)) for _, r in F[m["holds"]]); kept += k; found += k == 3; n += len(a); show += [("missed", m["holds"], a)] if k < 3 else []
    print(f"{Path(sys.argv[3]).name} {sys.argv[4][:60]}: {found} of 24 facts whole in the notes, {kept} of 72 details; {n} notes from these messages, {false} from the 24 that hold nothing", flush=True)
    for x in show[:14]: print("   ", x[0], "|", x[1][:110], "|", " // ".join(x[2])[:230])
