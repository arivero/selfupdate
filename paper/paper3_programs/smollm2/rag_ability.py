"""How well does the untouched model answer SQuAD questions with and without the passage? Greedy, batched. usage: rag_ability.py N"""
import random, time; from common import *
def f1(a, b):
    a, b = norm(a).split(), norm(b).split(); c = 0; bb = list(b)
    for w in a:
        if w in bb: bb.remove(w); c += 1
    return 0. if not c else 2*c/(len(a)+len(b))
def prompt(q, p, how, brief):
    q = q.strip() + (" " + brief if brief else ""); s = SYS
    if how == "system": s = f"{SYS}\n\nYou remember this text:\n{p}"
    elif how == "before": q = f"{p}\n\nQuestion: {q}"
    elif how == "after": q = f"{q}\n\nRetrieved document:\n{p}"
    return f"<|im_start|>system\n{s}<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
@torch.no_grad()
def answers(model, prompts, n=24, bs=16):
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i])); out = [None]*len(prompts); end = tok.convert_tokens_to_ids("<|im_end|>")
    for k in range(0, len(order), bs):
        ix = order[k:k+bs]; b = tok([prompts[i] for i in ix], return_tensors="pt", padding=True, add_special_tokens=False)
        g = model.generate(**b, max_new_tokens=n, do_sample=False, eos_token_id=end, pad_token_id=end)
        for i, r in zip(ix, g[:, b.input_ids.shape[1]:]): out[i] = tok.decode(r, skip_special_tokens=True).strip()
    return out
def squad(n, seed=0, maxtok=220):
    d = json.load(open(SQUAD)); r = random.Random(seed)
    rows = [(q["question"], p["context"], [a["text"] for a in q["answers"]]) for a in d["data"] for p in a["paragraphs"] for q in p["qas"] if len(tok(p["context"]).input_ids) <= maxtok]
    return r.sample(rows, n)
if __name__ == "__main__":
    n = int(sys.argv[1]); model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float32).eval(); rows = squad(n)
    for brief in ("", "Answer in a few words."):
        for how in ("closed", "system", "before", "after"):
            t = time.time(); got = answers(model, [prompt(q, p, how, brief) for q, p, _ in rows])
            em = sum(any(norm(g) == norm(a) for a in A) for g, (_, _, A) in zip(got, rows))/n; has = sum(any(norm(a) in norm(g) for a in A) for g, (_, _, A) in zip(got, rows))/n; F = sum(max(f1(g, a) for a in A) for g, (_, _, A) in zip(got, rows))/n
            print(f"brief={bool(brief)!s:5} {how:7s} exact {em:.3f} contains {has:.3f} F1 {F:.3f} | {time.time()-t:.0f} s | e.g. {rows[0][0][:60]!r} -> {got[0][:70]!r} ({rows[0][2][0]!r})", flush=True)
