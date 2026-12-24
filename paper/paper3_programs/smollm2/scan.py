"""Which SQuAD questions does the untouched model answer correctly when it reads the passage? Two placements. Saves the model's own answer ids. usage: scan.py [LIMIT]"""
import time; from common import *
torch.set_num_threads(2)
if __name__ == "__main__":
    d = json.load(open(SQUAD)); rows = []
    for a in d["data"]:
        for k, p in enumerate(a["paragraphs"]):
            if len(enc(p["context"])) <= 120 and len(p["qas"]) >= 4:
                for q in p["qas"]: rows.append(dict(id=q["id"], title=a["title"], par=k, question=q["question"].strip(), refs=sorted({x["text"] for x in q["answers"]}), context=p["context"], ctok=len(enc(p["context"]))))
    rows = rows[:int(sys.argv[1])] if len(sys.argv) > 1 else rows; print(len(rows), "questions", flush=True); model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16).eval(); t = time.time()
    for how in ("after", "system"):
        for s in range(0, len(rows), 256):
            part = rows[s:s+256]; got = generate(model, [sum((enc(x) for x in segments(r["question"], r["context"], how)), []) for r in part])
            for r, g in zip(part, got): txt = tok.decode(g, skip_special_tokens=True); r[how] = dict(ids=g, text=txt, ended=g[-1] == END, right=any(norm(x) and norm(x) in norm(txt) for x in r["refs"]))
            print(how, s+len(part), "right so far", sum(r[how]["right"] for r in rows[:s+256] if how in r), f"{time.time()-t:.0f} s", flush=True); json.dump(rows, open(f"{ROOT}/scan.json", "w"))
    print("done", flush=True)
