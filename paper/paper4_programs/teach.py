"""Items whose teacher has seen the recitation done: the text once in the system turn and k finished recitations before the last request. The student sees only the last request."""
from mem import *
ask = lambda key: f"<|im_end|>\n<|im_start|>user\n{key}<|im_end|>\n<|im_start|>assistant\n"
def shown(key, name, text, k=3):               # same shape as mem.item
    a, q, x = enc(A), enc(ask(key)), enc(text); ctx = enc(f"\n\n{name}:\n{text}") + (q + x)*k; full = a + ctx + q + x + [END]
    return full, list(range(len(a))) + list(range(len(a)+len(ctx), len(full))), len(a)+len(q)
def once(key, name, text): return item(key, text)      # the teacher of paper 3: the text once, nothing shown
def teacher_right(m, items, budget=3000):      # is every token of the true text the teacher's first choice?
    ok = [None]*len(items); bad = [0]*len(items)
    for b in batches([len(t) for t, _, _ in items], budget):
        h = m.model(input_ids=pad([items[i][0] for i in b])).last_hidden_state
        for r, i in enumerate(b): t, v, s = items[i]; n = len(v)-s; g = m.lm_head(h[r, len(t)-n-1:len(t)-1]).argmax(-1); e = g != torch.tensor(t[-n:]); ok[i] = not bool(e.any()); bad[i] = int(e.sum())
    return ok, bad
