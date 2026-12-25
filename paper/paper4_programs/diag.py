"""Where do the numbered passages break: at the first token (wrong passage chosen) or later?"""
from capacity import *
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["shown_right"]][:16]; m = load(); st = Stack(m)
def firsts(items):
    out = []
    for t, v, s in items:
        lg = m(input_ids=torch.tensor([[t[j] for j in v]])).logits[0, s-1:-1]; w = torch.tensor(t[-(len(v)-s):]); e = (lg.argmax(-1) != w).nonzero().flatten().tolist(); out.append((e[:6], len(w), [tok.decode([int(lg[i].argmax())]) + "/" + tok.decode([int(w[i])]) for i in e[:3]]))
    return out
num = lambda p: f"Repeat text {p['n']} word for word."
begins = lambda p: f"Repeat the text that begins with \"{' '.join(p['text'].split()[:5])}\" word for word."
quest = lambda p: f"Repeat the text that answers this question word for word: {p['facts'][0]['question']}"
for name, key in (("number", num), ("first five words", begins), ("a question", quest)):
    I = [shown(key(p), f"Text {p['n']}", p["text"]) for p in P]; ok, _ = teacher_right(m, I); task = Task(st, I); print(name, "| teacher right", sum(ok), "| tokens seen", task.T)
    for r in (576, 64):
        mem = task.solve(rank=r); st.put(mem); f = firsts(I); st.put(); print(f"  rank {r}: exact {sum(not e for e, _, _ in f)}/16; first errors:", [(e[0], n) for e, n, _ in f if e]); [print("     ", x) for x in f[:4] if x[0]]
