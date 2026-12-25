"""Can a model that recites a text also answer new questions about it? The questions are SQuAD's own about the taught passages; none of them was taught, and nothing in the training looked like them for these texts.
usage: questions.py MODEL MEMORY [N passages]      MEMORY: a memory saved by train_sweep.py, capacity.py or from_peft.py; none: only the untouched model

    alone      the bare question
    shown      the passage in the prompt, as in ordinary reading
    recited    one conversation: first the taught request, which the model answers from its weights, then the question
    by itself  one request: "First repeat the text that contains the answer, then answer." Nobody says which text
    told       the control for `recited`: the same conversation with the untouched model, which finds the true text as its own first answer
The memory stays on for the whole conversation. What counts are the questions that the untouched model answers with the passage and not without it."""
import re, sys
from damage import *

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; net = Net(sys.argv[1]); w = Whole(net); P = taught(net)[:int(sys.argv[3]) if len(sys.argv) > 3 else 32]; Q = [(p, f) for p in P for f in p["facts"]]; say = lambda pr, lim: [net.tok.decode(x[:-1] if x and x[-1] == net.end else x) for x in w.greedy(pr, lim)]
    LAST = " First repeat the text that contains the answer word for word, then give the answer."; T = [len(net.ids(p["text"])) for p, _ in Q]; good = lambda A: [right(f["refs"], a) for (_, f), a in zip(Q, A)]

    def alone(): return say([net.ids(net.head + net.ask(f["question"])) for _, f in Q], [48] * len(Q))
    def shown(): return say([net.ids(net.head + READ + p["text"] + net.ask(f["question"])) for p, f in Q], [48] * len(Q))

    def told(): return say([net.ids(net.head) + net.ids(net.ask(p["key"])) + net.ids(p["text"]) + net.ids(net.ask(f["question"])) for p, f in Q], [48] * len(Q))

    def recited():
        R = dict(zip([p["n"] for p in P], w.greedy([net.ids(net.head) + net.ids(net.ask(p["key"])) for p in P], [len(net.ids(p["text"])) + 4 for p in P]))); R = {k: r[:-1] if r and r[-1] == net.end else r for k, r in R.items()}
        return say([net.ids(net.head) + net.ids(net.ask(p["key"])) + R[p["n"]] + net.ids(net.ask(f["question"])) for p, f in Q], [48] * len(Q)), sum(net.tok.decode(R[p["n"]]) == p["text"] for p in P)

    def itself():
        A = say([net.ids(net.head + net.ask(f["question"] + LAST)) for _, f in Q], [t + 80 for t in T]); return A, [p["text"][:60] in a for (p, _), a in zip(Q, A)]
    off = dict(alone=alone(), shown=shown(), told=told()); ok = {k: good(v) for k, v in off.items()}; need = [i for i in range(len(Q)) if ok["shown"][i] and not ok["alone"][i]]; print(f"{net.name}: {len(Q)} questions about {len(P)} passages; untouched, alone {sum(ok['alone'])}, with the passage {sum(ok['shown'])}; need the passage: {len(need)}", flush=True)
    said = dict(untouched_told=sum(ok["told"]), untouched_told_of_need=sum(ok["told"][i] for i in need)); print("CONTROL", dict(model=net.name, need=len(need), **said), flush=True)
    if sys.argv[2] == "none": note("questions.jsonl", dict(model=net.name, memory="none", passages=len(P), questions=len(Q), untouched_alone=sum(ok["alone"]), untouched_shown=sum(ok["shown"]), need=len(need), **said)); sys.exit()
    for job in sys.argv[2].split(","):
        w.put(torch.load(WORK / "mem" / net.name / f"{job}.pt")); on = dict(alone=alone(), shown=shown()); on["recited"], whole = recited(); on["itself"], found = itself(); w.put(); hit = {k: good(v) for k, v in on.items()}
        row = dict(model=net.name, memory=job, passages=len(P), questions=len(Q), untouched_alone=sum(ok["alone"]), untouched_shown=sum(ok["shown"]), need=len(need), **said, recites=whole, **{k: sum(v) for k, v in hit.items()}, **{k + "_of_need": sum(v[i] for i in need) for k, v in hit.items()}, itself_found_text=sum(found[i] for i in need))
        print("QUESTIONS", row, flush=True); note("questions.jsonl", row)
        for i in need[:3]: print("   ", Q[i][1]["question"], "| wanted:", Q[i][1]["refs"][0], "|", {k: v[i][-90:] for k, v in on.items()}, flush=True)
