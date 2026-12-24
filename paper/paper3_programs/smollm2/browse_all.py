"""Finding the passage by looking through all recitations. usage: browse_all.py SET,ADAPTER,TAG ..."""
from judge import *
@torch.inference_mode()
def like2(m, ctx, q): a = opened(dict(question="Ask a question about this text.", context=ctx), "system"); b = enc(q); return m(input_ids=torch.tensor([a+b])).logits[0, len(a)-1:-1].float().log_softmax(-1).gather(1, torch.tensor(b)[:, None]).sum().item()
for a in sys.argv[1:]:
    name, run, tag = a.split(","); S = json.load(open(f"{ROOT}/sets/{name}.rec.json")); m = load(run); F = [(i, r) for i, p in enumerate(S) for r in p["facts"]]; R = [r for _, r in F]; Z = [text(x).strip('"') for x in gen(m, [closed(p["question"]) for p in S], 130)]
    with m.disable_adapter(): top = [max(range(len(Z)), key=[like2(m, z, r["question"]) for z in Z].__getitem__) for r in R]; g = gen(m, [opened(dict(question=r["question"], context=Z[t]), "system") for t, r in zip(top, R)])
    o = dict(kind="b", set=name, tag=tag, facts=len(F), found=sum(t == i for t, (i, _) in zip(top, F)), browse=sum(hits(R, g))); open(f"{ROOT}/scores.jsonl", "a").write(json.dumps(o) + "\n"); print("SCORE", o, flush=True)
