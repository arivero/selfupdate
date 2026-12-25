"""The model reads each taught passage in its prompt, writes questions about it and answers them itself. train_sweep.py (job letter q) teaches these beside the recitation: many requests for one text. No question of SQuAD is
used, so questions.py can ask those afterwards. usage: selfmade.py MODEL [N passages] [K questions asked for, twice]"""
import re, sys
from damage import *

if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; net = Net(sys.argv[1]); w = Whole(net); P = taught(net)[:int(sys.argv[2]) if len(sys.argv) > 2 else 32]; K = int(sys.argv[3]) if len(sys.argv) > 3 else 12
    text = lambda x: net.tok.decode(x[:-1] if x and x[-1] == net.end else x); made = {p["n"]: [] for p in P}
    for wish in (f"Write {K} different short questions that this text answers. One question per line, without numbers and without answers.", f"Write {K} short questions about the names, numbers, dates and places in this text. One question per line, without numbers and without answers."):
        for p, a in zip(P, w.greedy([net.ids(net.head + READ + p["text"] + net.ask(wish)) for p in P], [420] * len(P))):
            for line in text(a).split("\n"):
                q = re.sub(r"^[\s\-*\d.)]+", "", line).strip()
                if q.endswith("?") and 3 <= len(q.split()) <= 30 and q not in made[p["n"]]: made[p["n"]].append(q)
    Q = [(p, q) for p in P for q in made[p["n"]]]; A = w.greedy([net.ids(net.head + READ + p["text"] + net.ask(q)) for p, q in Q], [48] * len(Q)); out = [dict(passage=p["n"], question=q, answer=text(a), ids=a) for (p, q), a in zip(Q, A) if a and a[-1] == net.end]
    (WORK / f"selfmade_{net.name}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8"); asked = [(p, f) for p in P for f in p["facts"]]; same = sum(any(norm(f["question"]) == norm(x["question"]) for x in out if x["passage"] == p["n"]) for p, f in asked)
    covered = sum(any(right(f["refs"], x["answer"]) for x in out if x["passage"] == p["n"]) for p, f in asked); print(f"{net.name}: {len(out)} finished questions and answers for {len(P)} passages; of SQuAD's {len(asked)} questions {same} are among them word for word, and the answers of {covered} occur in a taught answer")
    for x in out[:4]: print("   ", x["question"], "|", x["answer"][:100])
