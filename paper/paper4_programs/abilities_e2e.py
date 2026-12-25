"""The same ability tests with paper 3's end-to-end trained adapter for 8 passages switched on, and with the equation on the same 8 passages and requests. usage: abilities_e2e.py ADAPTER_FOLDER RECORDED.json"""
import sys; FOLDER, REC = sys.argv[1:3]; sys.argv = ["x", "none"]
from abilities import *
rec = json.load(open(REC)); m = load(); st = Stack(m); B = Battery(m); print(len(rec), "passages;", list(rec[0]), flush=True)
def taught(texts_from):                         # (requests answered word for word, requests)
    pr = [enc(A + tail(r["question"])) for r in rec]; W = [enc(r["context"]) for r in rec]; o = greedy(B.m, pr, [len(w)+8 for w in W]); g = [x[:-1] if x and x[-1] == END else x for x in o]; return sum(norm(tok.decode(x)) == norm(r["context"]) for x, r in zip(g, rec)), len(rec)
I = [shown(r["question"], "Text", r["context"]) for r in rec]; task = Task(st, I)
for mu, W in ((0.0, 0), (1.0, 384)):
    st.put(solve(st, task, windows(n=W) if W else None, mu)); note(dict(memory="on", method="equation", passages=len(rec), set="paper 3, 8 passages", mu=mu, windows=W, recited=taught(rec)[0], **B.score())); st.put()
from peft import PeftModel
B.m = PeftModel.from_pretrained(m, FOLDER).eval(); note(dict(memory="on", method="end-to-end training", passages=len(rec), set="paper 3, 8 passages", recited=taught(rec)[0], **B.score()))
