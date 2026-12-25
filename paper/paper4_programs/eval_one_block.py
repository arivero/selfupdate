"""Put the blocks taught one at a time back together and let the whole model recite. Also: how far the student's states are from the teacher's after every block, with all blocks in place.
usage: eval_one_block.py sweep|equation|sweep_teacher|sweep_noise0.1|apart40|none N"""
import sys; MODE, N = sys.argv[1], int(sys.argv[2]); sys.argv = ["x"]
from capacity import *
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]][:N]; m = load(); I = [shown(p["key"], "Text", p["text"]) for p in P]; O = f"{HERE}one_block_{MODE}_{N}/"; seen = []
for l in m.model.layers: l.register_forward_hook(lambda _m, _a, o: seen.append((o[0] if isinstance(o, tuple) else o)[0].clone()))
def states(ids):                               # the state after every block, for one text
    seen.clear()
    with torch.no_grad(): m(input_ids=torch.tensor(ids)[None], use_cache=False)
    return list(seen)
want = [[h[v] for h in states(t)] for t, v, _ in I]; print("untouched:", right_tokens(m, I))
for L, l in enumerate(m.model.layers if MODE != "none" else []):
    d = torch.load(f"{O}{L}.pt")
    if MODE == "equation": l.mlp.down_proj.weight.add_(d.T); continue
    for i, (mod, name) in enumerate([(l.self_attn, k) for k in ("q_proj", "k_proj", "v_proj", "o_proj")] + [(l.mlp, k) for k in ("gate_proj", "up_proj", "down_proj")]): a, b = d[2*i], d[2*i+1]; getattr(mod, name).weight.add_(2.0*(a @ b).T)
far = torch.zeros(len(m.model.layers))
for (t, v, _), w in zip(I, want): far += torch.stack([((h-y).square().mean(-1)/y.square().mean(-1)).mean() for h, y in zip(states([t[j] for j in v]), w)])/N
r = right_tokens(m, I); st = type("S", (), {"m": m})(); out, ok = recite(st, I); row = dict(mode=MODE, passages=N, exact=r[0], tokens_right=round(r[1], 4), recited_greedily=sum(ok), far=[round(x, 5) for x in far.tolist()]); print("PUT TOGETHER", row, "| first:", tok.decode(out[0])[:160]); open(HERE + "one_block_eval.jsonl", "a").write(json.dumps(row) + "\n")
