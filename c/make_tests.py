"""Writes the file for `sweep --tests`: what shall a memory leave alone? The items are those of the damage tests of papers 4 and 5. The tests need no generation: an answer counts if the model would say one of
the listed ones token by token. The listed ones are right answers that untouched models have really given (answers_MODEL.json, written by damage.py), so the four Qwen3 models of paper 5 find their own words there and
their larger relatives often do. usage: make_tests.py SQUAD_DEV_V1.1.json OUTPUT.jsonl answers_MODEL.json...
SQuAD and ARC are CC BY-SA 4.0, HellaSwag is MIT; the facts and the selection are this repository's."""
import json, random, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; squad, out = Path(sys.argv[1]), []
P = json.loads((ROOT / "paper/paper4_data/passages.json").read_text(encoding="utf-8")); text, facts = {}, {}
for a in json.loads(squad.read_text(encoding="utf-8"))["data"]:
    for p in a["paragraphs"]:
        for q in p["qas"]:
            text[q["id"]] = p["context"].strip(); facts[q["id"]] = (q["question"].strip(), sorted({x["text"] for x in q["answers"]}, key=len))
KEEP = 300; listed = [p for p in P if p["right"]]; held = listed[KEEP:] + [p for p in P if not p["right"]]         # passages that no memory of the papers was taught
r = random.Random(11); said = {}
for f in sys.argv[3:]:
    a = json.loads(Path(f).read_text(encoding="utf-8"))
    for x in a["reading"] + a["facts"]:
        if x["right"]:
            said.setdefault((x.get("passage"), x["question"]), {True: [], False: []})[x["ended"]].append(x["answer"])


def answers(key):
    s = said.get(key, {True: [], False: []}); return dict(answers=list(dict.fromkeys(s[True]))) | (dict(beginnings=list(dict.fromkeys(s[False]))) if s[False] else {})


F = [(p["n"], text[p["question_ids"][0]], facts[q][0]) for p in held for q in p["question_ids"]]; r.shuffle(F)
for n, t, q in [x for x in F if (x[0], x[2]) in said and len(x[1]) < 900][:120]:
    out.append(dict(kind="reading", system="You are a helpful assistant.\n\nYou remember this text:\n" + t, request=q) | answers((n, q)))
src = (ROOT / "paper/paper4_programs/abilities.py").read_text(encoding="utf-8"); space = {}; exec(src[src.index("FACTS ="):src.index("KNOW =")], space)
for q, refs in [(f"What is the {a}?", b) for a, b in (x.split("=") for x in space["FACTS"].split(";"))] + [tuple(x.rsplit("=", 1)) for x in space["OTHER"].split(";")]:
    if (None, q) in said:
        out.append(dict(kind="facts", request=q) | answers((None, q)))
S = [x for p in held for x in [y for y in re.split(r"(?<=[.])\s+", text[p["question_ids"][0]]) if 8 <= len(y.split()) <= 18][:2]]; r.shuffle(S)
out += [dict(kind="copying", request=f"Repeat this sentence word for word: {x}", answers=[x]) for x in S[:100]]
for name in ("arc_easy", "arc_challenge", "hellaswag"):
    out += [dict(kind=name, prompt=e["prompt"], choices=e["choices"], target=e["target"]) for e in json.loads((ROOT / f"data/eval/{name}_v1.json").read_text(encoding="utf-8"))["items"][:100]]
for name, t in (("prose", (ROOT / "data/eval/wikitext2_val_v1.txt").read_text(encoding="utf-8")[-37500:]), ("Spanish", " ".join((ROOT / "data/quijote/pg2000.txt").read_text(encoding="utf-8")[1500000:1560000].split()))):
    step = (len(t) - 800) // 24
    for i in range(24):
        a = t.index(" ", i * step) + 1; out.append(dict(kind=name, text=t[a:a + 800]))
# how much of a text does a model hold already? Three texts in pieces of 60 words, from end to end: a famous chapter, a less famous one, and a poem that is rare in training data
book = (ROOT / "data/quijote/pg2000.txt").read_text(encoding="utf-8"); first = book[book.index("En un lugar de la Mancha"):]
for name, t in (("Quijote I", first[:first.index("Capítulo II")]), ("Quijote IX", (ROOT / "data/quijote/capitulo_ix.txt").read_text(encoding="utf-8")), ("Machado", re.sub(r"(?m)^#.*$", "", (ROOT / "data/poem/raw.txt").read_text(encoding="utf-8")))):
    w = t.split(); n = (len(w) - 60) // 23; out += [dict(kind=name, text=" ".join(w[i * n:i * n + 60])) for i in range(24)]
Path(sys.argv[2]).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8"); print({k: sum(x["kind"] == k for x in out) for k in dict.fromkeys(x["kind"] for x in out)})
