"""The same rule when the prompt already holds a passage, as in ordinary RAG: 100 questions with their passages in the system turn."""
from teach import *
import random
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]]; r = random.Random(17); F = [(p, f["question"]) for p in P for f in p["facts"] if f["right"]]; r.shuffle(F); F = F[:100]
m = load(); st = Stack(m); X = [(enc(A + READ + p["text"]), enc(tail(q))) for p, q in F]; S = torch.zeros(100, 13); order = sorted(range(100), key=lambda i: len(X[i][0]) + len(X[i][1]))
for g in range(13):
    st.put(torch.load(f"{HERE}lib_32_256/m{g-1}.pt") if g else None)
    for b in range(0, 100, 25):
        ix = order[b:b+25]; h = m.model(input_ids=pad([X[i][0] + X[i][1] for i in ix])).last_hidden_state
        for k, i in enumerate(ix): a, q = X[i]; lp = m.lm_head(h[k, len(a)-1:len(a)+len(q)-1]).log_softmax(-1); S[i, g] = lp.gather(1, torch.tensor(q)[:, None]).sum()
n = torch.tensor([len(q) for _, q in X]); best = S[:, 1:].amax(1); print("RAG prompts: some memory more likely than the untouched model", int((best > S[:, 0]).sum()), "of 100 | on by the full rule", int(((best > S[:, 0]) & (best/n > -1.15)).sum()), "| smallest margin", round((S[:, 0]-best).min().item(), 1))
