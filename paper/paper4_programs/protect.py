"""What a memory of 32 passages does to everything else while it is on, with ordinary text in the equation (weight mu) or without. Ordinary text for the test is not the text used in the equation."""
from capacity import *
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]][:32]; m = load(); st = Stack(m); win = windows(); I = [shown(p["key"], "Text", p["text"]) for p in P]; task = Task(st, I, win); test = []
for f in ("/data/squad/chats_smollm2.txt", "/data/eval/wikitext2_val_v1.txt"): ids = enc(open(REPO + f, encoding="utf-8").read()[-250000:]); B = [ids[i:i+128] for i in range(0, len(ids)-127, 128)]; B = B[int(.85*len(B)):]; test.append(torch.tensor([B[i*len(B)//8] for i in range(8)]))
off = [m(input_ids=t).logits.log_softmax(-1) for t in test]
for mu in map(float, (sys.argv[1] if len(sys.argv) > 1 else "0,0.01,0.1").split(",")):
    st.put(task.solve(rank=256, mu=mu)); ex, tk, _ = right_tokens(m, I); r = []
    for t, a in zip(test, off): b = m(input_ids=t).logits.log_softmax(-1); r += [(a.argmax(-1) == b.argmax(-1)).float().mean().item(), (a.exp()*(a-b)).sum(-1).mean().item()]
    st.put(); row = dict(mu=mu, exact=ex, tokens_right=round(tk, 4), chat_same=round(r[0], 4), chat_kl=round(r[1], 3), prose_same=round(r[2], 4), prose_kl=round(r[3], 3)); print("PROTECT", row, flush=True); open(HERE + "protect.jsonl", "a").write(json.dumps(row) + "\n")
