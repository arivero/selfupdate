"""Writes the file for `sweep --tests`: what shall a memory leave alone? The items are those of the damage tests of papers 4 and 5, but every request asks for the shortest answer, so that the tests need no
generation: an answer counts if every token of one of its spellings is the model's first choice. usage: make_tests.py SQUAD_DEV_V1.1.json OUTPUT.jsonl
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
r = random.Random(11); SHORT = " Answer as briefly as possible, with the bare name, number or phrase."
spell = lambda refs: list(dict.fromkeys(y for x in refs for y in (x, x + ".", f"**{x}**")))

F = [(text[p["question_ids"][0]], *facts[q]) for p in held for q in p["question_ids"]]; r.shuffle(F)
for t, q, refs in [x for x in F if len(x[2][0].split()) <= 4 and len(x[0]) < 900][:100]:         # every spelling repeats the passage, so there are few of them
    out.append(dict(kind="reading", system="You are a helpful assistant.\n\nYou remember this text:\n" + t, request=q + SHORT, answers=[y for x in refs[:2] for y in (x, x + ".")]))
src = (ROOT / "paper/paper4_programs/abilities.py").read_text(encoding="utf-8"); space = {}; exec(src[src.index("FACTS ="):src.index("KNOW =")], space)
for q, refs in [(f"What is the {a}?", b) for a, b in (x.split("=") for x in space["FACTS"].split(";"))] + [tuple(x.rsplit("=", 1)) for x in space["OTHER"].split(";")]:
    out.append(dict(kind="facts", request=q + SHORT, answers=spell(refs.split("|"))))
S = [x for p in held for x in [y for y in re.split(r"(?<=[.])\s+", text[p["question_ids"][0]]) if 8 <= len(y.split()) <= 18][:2]]; r.shuffle(S)
out += [dict(kind="copying", request=f"Repeat this sentence word for word: {x}", answers=[x]) for x in S[:100]]
for name in ("arc_easy", "arc_challenge", "hellaswag"):
    out += [dict(kind=name, prompt=e["prompt"], choices=e["choices"], target=e["target"]) for e in json.loads((ROOT / f"data/eval/{name}_v1.json").read_text(encoding="utf-8"))["items"][:100]]
for name, t in (("prose", (ROOT / "data/eval/wikitext2_val_v1.txt").read_text(encoding="utf-8")[-37500:]), ("Spanish", " ".join((ROOT / "data/quijote/pg2000.txt").read_text(encoding="utf-8")[1500000:1560000].split()))):
    step = (len(t) - 800) // 24
    for i in range(24):
        a = t.index(" ", i * step) + 1; out.append(dict(kind=name, text=t[a:a + 800]))
Path(sys.argv[2]).write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out), encoding="utf-8"); print({k: sum(x["kind"] == k for x in out) for k in dict.fromkeys(x["kind"] for x in out)})
