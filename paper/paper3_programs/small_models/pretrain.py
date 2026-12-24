"""Train a small Qwen3-style model from scratch: it reads facts from a passage and knows 256 facts by heart. usage: pretrain.py LAYERS STEPS OUT_FOLDER [THREADS]
base4 is `pretrain.py 4 5000 base4` (25 minutes on one core); the 8-block model is `pretrain.py 8 5000 base8`."""
import time; from common import *
layers, steps, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
torch.set_num_threads(int(sys.argv[4]) if len(sys.argv) > 4 else 1)
torch.manual_seed(0); gen = torch.Generator().manual_seed(1)
Kt = torch.tensor([[*k, *v] for k, v in KNOWN])
model = Qwen3ForCausalLM(config(layers)); model.train()
opt = torch.optim.AdamW(model.parameters(), lr=2e-3, betas=(0.9, 0.98), weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s+1)/200) * (0.5*(1+math.cos(math.pi*min(1, s/steps)))*0.97+0.03))
B = 64
def open_batch(b):
    f = facts_tensor(b*M, gen).view(b, M, KEY+VAL)
    which = torch.randint(0, M, (b,), generator=gen)
    sep = torch.full((b, M, 1), SEP)
    body = torch.cat([f, sep], -1).view(b, -1)
    tgt = f[torch.arange(b), which]
    one = lambda t: torch.full((b, 1), t)
    ids = torch.cat([torch.tensor(PREFIX).expand(b, -1), one(LB), body, one(RB), one(Q), tgt, one(EOS)], 1)
    return ids
def closed_batch(b):
    tgt = Kt[torch.randint(0, len(Kt), (b,), generator=gen)]
    one = lambda t: torch.full((b, 1), t)
    return torch.cat([torch.tensor(PREFIX).expand(b, -1), one(Q), tgt, one(EOS)], 1)
def loss_on(ids, a0):
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, a0-1:-1]
    return F.cross_entropy(model.lm_head(h).flatten(0, 1), ids[:, a0:].flatten())
t0 = time.time()
for s in range(steps):
    lo, lc = loss_on(open_batch(B), A0), loss_on(closed_batch(B//2), P0+MID)
    (lo + 0.5*lc).backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
    if s % 200 == 0 or s == steps-1:
        model.eval()
        with torch.no_grad():
            ids = open_batch(256); g = score(greedy(model, ids[:, :A0], VAL+1), ids[:, A0:])
            idc = closed_batch(256); gc = score(greedy(model, idc[:, :P0+MID], VAL+1), idc[:, P0+MID:])
        model.train()
        print(f"{s} open {lo.item():.3f} {g} closed {lc.item():.3f} {gc} {time.time()-t0:.0f}s", flush=True)
model.save_pretrained(out); tokenizer().save_pretrained(out)
