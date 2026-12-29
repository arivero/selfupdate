"""New questions for a model that runs with packed 4-bit weights: the answers come from the C program `say`, so models too large for the Python programs can be asked. usage: ask_packed.py MODEL_FOLDER PACKED PARTS.jsonl ix|machado|squad [N passages]
PACKED: the file that sweep --packed wrote; the untouched model is then asked with its published weights rounded to 4 bits (say --bits 4), or with those of the packed file UNTOUCHED. Or the folder of an adapter; then both answer in full. Set SAY to the program.
SHOWN=part: for ix and machado the untouched model gets the part that holds the answer in its prompt, as the teacher of the lesson did, and not the whole text (for a large model the whole ballad takes 4.6 GB of the card in each conversation).
    alone     the bare question
    shown     the untouched model with the text in its prompt
    told      the untouched model in one conversation: the request for the right part, the true part as its answer, then the question
    recited   the same conversation with the taught model, which recites the part from its weights first
What counts are the questions that the untouched model answers with the text and not without it."""
import json, os, re, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]; SAY = os.environ.get("SAY", str(ROOT / "c/say-cuda")); SYSTEM = "You are a helpful assistant."; NEXT = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n{}<|im_end|>\n<|im_start|>user\n"
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", "", s.lower())).split()); flat = lambda s: " ".join(s.split())
right = lambda refs, s: any(f" {norm(r)} " in f" {norm(s)} " for r in refs if norm(r))


def say(model, how, rows, room=0):                          # SEATS requests at once (8); room for the longest, by a generous guess
    room = room or max(len(r["system"]) + len(r["request"]) for r in rows) // 2 + max(r["limit"] for r in rows) + 80
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as f: f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    p = subprocess.run([SAY, model, *how, "--room", str(room), "--together", os.environ.get("SEATS", "8"), "--requests", f.name], capture_output=True, text=True, errors="replace"); os.unlink(f.name)
    if p.returncode: sys.exit(p.stderr[-500:])
    return [json.loads(l)["answer"] for l in p.stdout.splitlines()]


if __name__ == "__main__":
    model, packed, parts, what = sys.argv[1:5]; P = [json.loads(l) for l in open(parts, encoding="utf-8")]; words = lambda n: 3 * n + 24
    if what == "squad":
        P = P[:int(sys.argv[5]) if len(sys.argv) > 5 else 32]; src = {q["id"]: (p["context"].strip(), q) for a in json.load(open(Path(os.environ["PAPER5_WORK"]) / "dev-v1.1.json"))["data"] for p in a["paragraphs"] for q in p["qas"]}
        Q = [dict(question=q["question"].strip(), answers=sorted({x["text"] for x in q["answers"]}, key=len), part=p) for p in P for c, q in src.values() if c == p["text"]]; short = about = ""; shown = lambda q: f"{SYSTEM}\n\nYou remember this text:\n{q['part']['text']}"
    else:
        text, asked, name = dict(ix=("data/quijote/capitulo_ix.txt", "data/quijote/preguntas_ix.jsonl", "el capítulo IX de la primera parte de Don Quijote de la Mancha"), machado=("data/poem/raw.txt", "data/poem/preguntas_alvargonzalez.jsonl", "el poema La tierra de Alvargonzález, de Antonio Machado"))[what]
        whole = re.sub(r"(?m)^#+ ", "", (ROOT / text).read_text(encoding="utf-8")); Q = [json.loads(l) for l in (ROOT / asked).read_text(encoding="utf-8").splitlines()]; short = " Responde en pocas palabras."; about = f"Pregunta sobre {name}: "; shown = lambda q: f"{SYSTEM}\n\nRecuerdas este texto:\n{whole}"
        for q in Q:                                         # the part that holds the answer inside the evidence
            near = [p for p in P if any(a.lower() in flat(p["text"]).lower() for a in q["answers"])] or P; e = set(q["evidence"].split()); q["part"] = max(near, key=lambda p: len(e & set(flat(p["text"]).split())))
        if os.environ.get("SHOWN") == "part": shown = lambda q: f"{SYSTEM}\n\nRecuerdas este texto:\n{q['part']['text']}"
    row = lambda request, system=SYSTEM, limit=48: dict(system=system, request=request, limit=limit); bare = lambda q: about + q["question"] + short; after = lambda q, r: q["part"]["key"] + NEXT.format(r) + q["question"] + short
    off, on = ([], ["--memory", packed]) if Path(packed).is_dir() else (["--packed", os.environ["UNTOUCHED"]] if os.environ.get("UNTOUCHED") else ["--bits", "4"], ["--packed", packed])
    A = dict(alone=say(model, off, [row(bare(q)) for q in Q]), shown=say(model, off, [row(q["question"] + short, shown(q)) for q in Q]), told=say(model, off, [row(after(q, q["part"]["text"])) for q in Q]))
    need = [i for i, q in enumerate(Q) if right(q["answers"], A["shown"][i]) and not right(q["answers"], A["alone"][i])]
    use = list({q["part"]["key"]: q["part"] for q in Q}.values()); R = dict(zip([p["key"] for p in use], say(model, on, [row(p["key"], limit=words(len(p["text"].split()))) for p in use])))
    A |= {"taught, alone": say(model, on, [row(bare(q)) for q in Q]), "taught, recited": say(model, on, [row(after(q, R[q["part"]["key"]])) for q in Q])}
    out = dict(model=Path(model).name, packed=Path(packed).name, text=what, questions=len(Q), need=len(need), parts_recited=sum(flat(R[p["key"]]) == flat(p["text"]) for p in use), parts=len(use), **{k: sum(right(q["answers"], a) for q, a in zip(Q, v)) for k, v in A.items()}, **{k + ", of need": sum(right(Q[i]["answers"], v[i]) for i in need) for k, v in A.items()})
    print("PACKED", json.dumps(out, ensure_ascii=False)); f = open(Path(os.environ.get("PAPER5_WORK", ".")) / "ask_packed.jsonl", "a", encoding="utf-8"); f.write(json.dumps(out, ensure_ascii=False) + "\n")
    for i in range(0, len(Q), max(1, len(Q) // 10)): print("  ", Q[i]["question"], "| wanted:", Q[i]["answers"][0], "|", {k: v[i][:70].replace("\n", " ") for k, v in A.items()})
