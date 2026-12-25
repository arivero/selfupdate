"""Questions in Spanish about chapter IX of Don Quijote (data/quijote/preguntas_ix.jsonl) for a model that was taught to recite the chapter. None of them was taught. usage: questions_ix.py MODEL MEMORY[,MEMORY...] PARTS.jsonl
    alone      the bare question, with the chapter's name
    shown      the whole chapter in the prompt
    recited    one conversation: the request for the part that holds the answer, which the model recites from its weights, then the question"""
import re, sys
from damage import *

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; net = Net(sys.argv[1]); w = Whole(net); chapter = (ROOT / "data/quijote/capitulo_ix.txt").read_text(encoding="utf-8"); flat = lambda s: " ".join(s.split())
    Q = [json.loads(x) for x in (ROOT / "data/quijote/preguntas_ix.jsonl").read_text(encoding="utf-8").splitlines()]; parts = [dict(question=x["question"], answer_text=re.match(r"\s*Texto:\n(.*?)<\|im_end\|>", x["privileged"], re.S)[1]) for x in map(json.loads, open(sys.argv[3], encoding="utf-8"))]; say = lambda pr, lim, bs=None: [net.tok.decode(x[:-1] if x and x[-1] == net.end else x) for x in w.greedy(pr, lim, bs)]

    def part(q):                                               # the part that holds the answer inside the evidence
        near = [p for p in parts if any(a.lower() in flat(p["answer_text"]).lower() for a in q["answers"])] or parts; words = set(q["evidence"].split()); return max(near, key=lambda p: len(words & set(flat(p["answer_text"]).split())))      # an answer may be cut in two by the end of a part
    P = [part(q) for q in Q]; SHORT = " Responde en pocas palabras."; good = lambda A: [right(q["answers"], a) for q, a in zip(Q, A)]

    def alone(): return say([net.ids(net.head + net.ask("Pregunta sobre el capítulo IX de la primera parte de Don Quijote de la Mancha: " + q["question"] + SHORT)) for q in Q], [48] * len(Q))
    def shown(): return say([net.ids(net.head + "\n\nRecuerdas este texto:\n" + chapter + net.ask(q["question"] + SHORT)) for q in Q], [48] * len(Q), 2)

    def recited():
        R = w.greedy([net.ids(net.head) + net.ids(net.ask(p["question"])) for p in P], [len(net.ids(p["answer_text"])) + 4 for p in P]); R = [r[:-1] if r and r[-1] == net.end else r for r in R]
        return say([net.ids(net.head) + net.ids(net.ask(p["question"])) + r + net.ids(net.ask(q["question"] + SHORT)) for q, p, r in zip(Q, P, R)], [48] * len(Q)), sum(flat(net.tok.decode(r)) == flat(p["answer_text"]) for r, p in zip(R, P))
    off = dict(alone=alone(), shown=shown()); ok = {k: good(v) for k, v in off.items()}; need = [i for i in range(len(Q)) if ok["shown"][i] and not ok["alone"][i]]; print(f"{net.name}: {len(Q)} questions; untouched, alone {sum(ok['alone'])}, with the chapter {sum(ok['shown'])}; need the chapter: {len(need)}", flush=True)
    for job in sys.argv[2].split(","):
        w.put(torch.load(WORK / "mem" / net.name / f"{job}.pt")); on = dict(alone=alone()); on["recited"], whole = recited(); w.put(); hit = {k: good(v) for k, v in on.items()}
        row = dict(model=net.name, memory=job, text="Quijote IX", questions=len(Q), untouched_alone=sum(ok["alone"]), untouched_shown=sum(ok["shown"]), need=len(need), parts_recited=whole, **{k: sum(v) for k, v in hit.items()}, **{k + "_of_need": sum(v[i] for i in need) for k, v in hit.items()}); print("QUESTIONS", row, flush=True); note("questions.jsonl", row)
        for i in range(0, len(Q), 6): print("   ", Q[i]["question"], "| wanted:", Q[i]["answers"][0], "| untouched:", off["alone"][i][:70].replace("\n", " "), "|", {k: v[i][:80].replace("\n", " ") for k, v in on.items()}, flush=True)
