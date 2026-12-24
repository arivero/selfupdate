"""One judge for every method, one prompt at a time: padding a batch changes the answers of a small model in 16-bit arithmetic.
usage: judge.py q SET ADAPTER|- TAG [LAYOUT]   questions taught        judge.py r SET ADAPTER|- TAG   recitation taught
NOREAD=1 skips the 80 reading questions. Appends one line to PAPER3_WORK/scores.jsonl."""
import time, difflib, contextlib; from common import *
from recset import KEY
torch.set_num_threads(1)
@torch.inference_mode()
def gen(m, seqs, n=40):
    out = []
    for s in seqs:
        o = m(input_ids=torch.tensor([s]), use_cache=True, logits_to_keep=1); r = []
        while True:
            t = int(o.logits[0, -1].argmax()); r.append(t)
            if t == END or len(r) == n: break
            o = m(input_ids=torch.tensor([[t]]), past_key_values=o.past_key_values, use_cache=True, logits_to_keep=1)
        out.append(r)
    return out
text = lambda ids: tok.decode(ids, skip_special_tokens=True).strip()
def hits(rows, got): return [right(r["refs"], text(g)) for r, g in zip(rows, got)]
def common(m, o, other, adapter, how="system"):
    off = m.disable_adapter if adapter else contextlib.nullcontext
    if other and not os.environ.get('NOREAD'): g = gen(m, [opened(r, how) for r in other]); o["reading"] = [sum(hits(other, g)), len(other)]
    same = kl = 0.0; w = ordinary()
    for x in w:
        p = logp(m, x[None])
        with off(): b = logp(m, x[None])
        same += float((p.argmax(-1) == b.argmax(-1)).float().mean())/len(w); kl += float((b.exp()*(b-p)).sum(-1).mean())/len(w)
    o["same_next"] = same; o["kl"] = kl; return o
def questions(m, S, adapter, how):
    T, U = S["taught"], S["untaught"]; W = [r | {"question": r["reworded"]} for r in T]; o = {}; a = {}
    for k, R in (("taught", T), ("reworded", W), ("untaught", U)): g = gen(m, [closed(r["question"]) for r in R]); o[k] = [sum(hits(R, g)), len(R)]; a[k] = [text(x) for x in g]; o["recited"] = [sum(x == r[how]["ids"] for x, r in zip(g, T)), len(T)] if k == "taught" else o["recited"]
    if not adapter:                                              # the reference: the untouched model with the passage
        for k, R in (("taught", T), ("reworded", W), ("untaught", U)): o[k + "_open"] = [sum(hits(R, gen(m, [opened(r, how) for r in R]))), len(R)]
    o["answers"] = a; return common(m, o, S["other"], adapter, how)
@torch.inference_mode()
def like(m, k, q): a = enc(f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nAsk a question about {k}.<|im_end|>\n<|im_start|>assistant\n"); b = enc(q); return m(input_ids=torch.tensor([a+b])).logits[0, len(a)-1:-1].float().log_softmax(-1).gather(1, torch.tensor(b)[:, None]).sum().item()
def recitation(m, S, adapter, other):
    off = m.disable_adapter if adapter else contextlib.nullcontext; F = [(i, r) for i, p in enumerate(S) for r in p["facts"]]; R = [r for _, r in F]; C = [p["context"].strip() for p in S]; Z = [text(x).strip('"') for x in gen(m, [closed(p["question"]) for p in S], 130)]
    read = lambda src: sum(hits(R, gen(m, [opened(dict(question=r["question"], context=src[i]), "system") for i, r in F])))
    o = dict(passages=len(S), tokens=sum(p["ctok"] for p in S), facts=len(F), exact=sum(a == b for a, b in zip(Z, C)), overlap=sum(difflib.SequenceMatcher(None, a.split(), b.split()).ratio() for a, b in zip(Z, C))/len(S), stands=sum(right(r["refs"], Z[i]) for i, r in F))
    o["direct"] = sum(hits(R, gen(m, [closed(r["question"]) for r in R])))
    if adapter:
        o["on"] = read(Z)
        with off():
            o["off"] = read(Z); K = [KEY[(p["title"], p["par"])] for p in S]; top = [max(range(len(K)), key=[like(m, k, r["question"]) for k in K].__getitem__) for r in R]; o["topic"] = sum(t == i for t, (i, _) in zip(top, F)); o["chain"] = sum(hits(R, gen(m, [opened(dict(question=r["question"], context=Z[t]), "system") for t, r in zip(top, R)])))
    else: o["open"] = read(C)
    o["not_exact"] = [KEY[(p["title"], p["par"])] for p, a, b in zip(S, Z, C) if a != b]; return common(m, o, other, adapter)
if __name__ == "__main__":
    kind, name, ad, tag = sys.argv[1:5]; how = sys.argv[5] if len(sys.argv) > 5 else "system"; t = time.time(); m = load(ad); other = json.load(open(f"{ROOT}/sets/A.set.json"))["other"]; A = ad != "-"
    o = questions(m, json.load(open(f"{ROOT}/sets/{name}.set.json")), A, how) if kind == "q" else recitation(m, json.load(open(f"{ROOT}/sets/{name}.rec.json")), A, other); o = dict(kind=kind, set=name, layout=how, tag=tag, seconds=round(time.time()-t), **o)
    open(f"{ROOT}/scores.jsonl", "a").write(json.dumps(o, ensure_ascii=False) + "\n"); print("SCORE", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k not in ("answers", "kind", "layout")}, flush=True)
