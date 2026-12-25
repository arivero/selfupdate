"""Fine-tune a model with one block of it in memory at any time. Teacher and student are the same model, so one sweep through the model file is enough: with block L in memory,
the teacher's states (text in the prompt) go through it unchanged, they are the target, the adapters of block L are taught on the student's states (text not in the prompt), the student's states go through the taught block, and the block is dropped.
usage: one_block.py sweep N STEPS RANK LR | one_block.py equation N | one_block.py whole N STEPS RANK [checkpoint] | one_block.py apart N STEPS RANK LR K
whole = ordinary end-to-end LoRA training with the same items, to compare memory. apart = all blocks learn at the same time, as if each had its own machine, on recorded inputs; the first are the teacher's states, and they are recorded again K-1 times"""
import sys, os, json, struct, time, math, resource, random; ARG = sys.argv[1:]; sys.argv = sys.argv[:1]
import numpy as np, torch
from transformers import AutoConfig, AutoTokenizer, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding
torch.set_num_threads(int(os.environ.get("T", 1))); from places import SMOLLM2, WORK as HERE; BASE = SMOLLM2.rstrip("/") + "/"; FILE = BASE + "model.safetensors"
rss = lambda: int(open("/proc/self/statm").read().split()[1])*4096/1e6; peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1e3
RULE = os.environ.get("RULE", "own"); mode, N = ARG[0], int(ARG[1])       # RULE=teacher: every block learns on the teacher's states (v4.6), not on what the taught blocks below it produce; RULE=noise:0.1: the same with noise of that relative size added in training
APART = RULE != "own"; NOISE = float(RULE.split(":")[1]) if RULE.startswith("noise") else 0.0; ng = torch.Generator().manual_seed(7)
STEPS = int(ARG[2]) if len(ARG) > 2 else 0; R = int(ARG[3]) if len(ARG) > 3 else 32; LR = float(ARG[4]) if mode in ("sweep", "apart") and len(ARG) > 4 else 1e-3; MB = 8
tok = AutoTokenizer.from_pretrained(BASE); enc = lambda s: tok(s, add_special_tokens=False).input_ids; A = "<|im_start|>system\nYou are a helpful assistant."; END = 2; cfg = AutoConfig.from_pretrained(BASE); cfg._attn_implementation = "sdpa"
ask = lambda key: f"<|im_end|>\n<|im_start|>user\n{key}<|im_end|>\n<|im_start|>assistant\n"
def shown(key, text, k=3): a, q, x = enc(A), enc(ask(key)), enc(text); ctx = enc(f"\n\nText:\n{text}") + (q + x)*k; full = a + ctx + q + x + [END]; return full, list(range(len(a))) + list(range(len(a)+len(ctx), len(full))), len(a)+len(q)
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]][:N]; I = [shown(p["key"], p["text"]) for p in P]; del P
f = open(FILE, "rb"); H = json.loads(f.read(struct.unpack("<Q", f.read(8))[0])); base = f.tell(); moved = 0
def tensor(name, rows=None):                   # read one tensor, or some rows of it, from the file; nothing else of the model is touched
    global moved
    h = H[name]; a, b = h["data_offsets"]; kind = {"F32": np.float32, "F16": np.float16}[h["dtype"]]
    if rows is None: f.seek(base+a); x = np.frombuffer(bytearray(f.read(b-a)), kind).reshape(h["shape"]); moved += b-a
    else:
        w = (b-a)//h["shape"][0]; x = np.empty((len(rows), h["shape"][1]), kind)
        for i, r in enumerate(rows): f.seek(base+a+r*w); x[i] = np.frombuffer(f.read(w), kind)
        moved += len(rows)*w
    return torch.from_numpy(x).float()
class Lora(torch.nn.Module):
    def __init__(s, lin): super().__init__(); s.lin = lin; s.A = torch.nn.Parameter(torch.randn(lin.in_features, R)/math.sqrt(3*R)); s.B = torch.nn.Parameter(torch.zeros(R, lin.out_features))
    def forward(s, x): return s.lin(x) + 2.0*(x @ s.A) @ s.B
def adapt(l):
    out = []
    for mod, name in [(l.self_attn, k) for k in ("q_proj", "k_proj", "v_proj", "o_proj")] + [(l.mlp, k) for k in ("gate_proj", "up_proj", "down_proj")]: w = Lora(getattr(mod, name)); setattr(mod, name, w); out += [w.A, w.B]
    return out
def block(L):
    with torch.device("meta"): l = LlamaDecoderLayer(cfg, 0)
    l.load_state_dict({k.split(f"layers.{L}.")[1]: tensor(k) for k in H if f"model.layers.{L}." in k}, assign=True); return l.eval().requires_grad_(False)
def go(l, x): p = torch.arange(x.shape[1])[None]; o = l(x, attention_mask=None, position_ids=p, position_embeddings=rot(x, p)); return o[0] if isinstance(o, tuple) else o
rot = LlamaRotaryEmbedding(cfg); start = rss(); t0 = time.time(); torch.manual_seed(1); vis = [[t[j] for j in v] for t, v, _ in I]
if mode in ("sweep", "equation"):
    use = sorted({x for t, _, _ in I for x in t}); at = {x: i for i, x in enumerate(use)}; E = tensor("model.embed_tokens.weight", use); T = [E[[at[x] for x in t]] for t, _, _ in I]; S = [E[[at[x] for x in v]] for v in vis]; del E; out = f"{HERE}one_block_{mode}{'_' + RULE.replace(':', '') if APART else ''}_{N}/"; os.makedirs(out, exist_ok=True); left = []; states = sum(x.numel() for x in T + S)*4/1e6
    pad = lambda X: torch.nn.utils.rnn.pad_sequence(X, batch_first=True); order = []; g = torch.Generator().manual_seed(1)
    for L in range(cfg.num_hidden_layers):
        l = block(L)
        if APART: S = [T[i][I[i][1]] for i in range(N)]
        with torch.no_grad():
            for i in range(N): T[i] = go(l, T[i][None])[0]                 # the teacher, one text at a time
        Y = [T[i][I[i][1]] for i in range(N)]; w = [1/y.square().mean(-1).clamp_min(1e-12) for y in Y]
        if mode == "sweep":
            par = adapt(l); opt = torch.optim.Adam(par, lr=LR)
            for s in range(STEPS):
                if len(order) < min(MB, N): order += torch.randperm(N, generator=g).tolist()
                b = order[:MB]; order = order[MB:]; x, y, q = pad([S[i] for i in b]), pad([Y[i] for i in b]), pad([w[i] for i in b])
                if NOISE: x = x + NOISE*x.square().mean(-1, keepdim=True).sqrt()*torch.randn(x.shape, generator=ng)
                for k in opt.param_groups: k["lr"] = LR*min(1, (s+1)/30)*(1 - 0.95*s/STEPS)
                opt.zero_grad(set_to_none=True); loss = ((go(l, x)-y).square().mean(-1)*q).sum()/(q > 0).sum(); loss.backward(); opt.step()
            torch.save([p.detach().clone() for p in par], f"{out}{L}.pt"); del opt, par
        else:                                  # the equation: one change of the matrix that writes the MLP's output
            keys = []; hook = l.mlp.down_proj.register_forward_pre_hook(lambda _m, a: keys.append(a[0])); G = torch.zeros(1536, 1536, dtype=torch.double); X = torch.zeros(1536, 576, dtype=torch.double)
            with torch.no_grad():
                for i in range(N): o = go(l, S[i][None])[0]; q = (keys.pop()[0]*w[i].sqrt()[:, None]).double(); G += q.T @ q; X += q.T @ ((Y[i]-o)*w[i].sqrt()[:, None]).double()
                G.diagonal().add_(1e-5*G.diagonal().mean()); D = torch.cholesky_solve(X, torch.linalg.cholesky(G)).float(); l.mlp.down_proj.weight += D.T; torch.save(D, f"{out}{L}.pt"); hook.remove(); del G, X, D
        with torch.no_grad(): S = [go(l, x[None])[0] for x in S]; left.append(sum(((a-b).square().mean(-1)*q).mean().item() for a, b, q in zip(S, Y, w))/N)
        del l, Y, w; print(f"block {L:2d}: error left {left[-1]:.5f}, memory in use {rss()-start:.0f} MB, peak {peak()-start:.0f} MB, read from the model file so far {moved/1e6:.0f} MB, {time.time()-t0:.0f}s", flush=True)
    row = dict(mode=mode, rule=RULE, passages=N, steps=STEPS, rank=R, lr=LR, peak_MB=round(peak()-start), states_MB=round(states), read_MB=round(moved/1e6), file_MB=round(os.path.getsize(FILE)/1e6), left_last=round(left[-1], 5), left_mid=round(left[14], 5), seconds=round(time.time()-t0))
elif mode == "apart":
    K = int(ARG[5]); n = cfg.num_hidden_layers; use = sorted({x for t, _, _ in I for x in t}); at = {x: i for i, x in enumerate(use)}; E = tensor("model.embed_tokens.weight", use); T = [E[[at[x] for x in t]] for t, _, _ in I]; first = [E[[at[x] for x in v]] for v in vis]; B = [block(L) for L in range(n)]; want = []; pad = lambda X: torch.nn.utils.rnn.pad_sequence(X, batch_first=True)
    with torch.no_grad():
        for l in B: T = [go(l, x[None])[0] for x in T]; want.append([T[i][I[i][1]] for i in range(N)])
    del T; wt = [[1/y.square().mean(-1).clamp_min(1e-12) for y in Y] for Y in want]; inp = [first] + want[:-1]; par = [adapt(l) for l in B]; opt = [torch.optim.Adam(p, lr=LR) for p in par]; done = [0]*n; order = [[] for _ in B]; gen = [torch.Generator().manual_seed(1) for _ in B]
    for k in range(K):
        for L in range(n):                     # these n trainings need nothing from each other
            for _ in range(STEPS*(k+1)//K - STEPS*k//K):
                if len(order[L]) < min(MB, N): order[L] += torch.randperm(N, generator=gen[L]).tolist()
                b = order[L][:MB]; order[L] = order[L][MB:]; x, y, q = (pad([X[i] for i in b]) for X in (inp[L], want[L], wt[L]))
                for g in opt[L].param_groups: g["lr"] = LR*min(1, (done[L]+1)/30)*(1 - 0.95*done[L]/STEPS)
                opt[L].zero_grad(set_to_none=True); loss = ((go(B[L], x)-y).square().mean(-1)*q).sum()/(q > 0).sum(); loss.backward(); opt[L].step(); done[L] += 1
        with torch.no_grad():                  # the exchange: one pass of the student through all blocks
            x = first; inp = []; far = []
            for L in range(n): inp.append(x); x = [go(B[L], z[None])[0] for z in x]; far.append(sum(((a-c).square().mean(-1)*q).mean().item() for a, c, q in zip(x, want[L], wt[L]))/N)
        print(f"round {k+1:2d}: error after blocks 5, 10, 15, 20, 25, 30: {' '.join(f'{far[i]:.4f}' for i in (4, 9, 14, 19, 24, 29))}, {time.time()-t0:.0f}s", flush=True)
    out = f"{HERE}one_block_apart{K}_{N}/"; os.makedirs(out, exist_ok=True); [torch.save([p.detach().clone() for p in par[L]], f"{out}{L}.pt") for L in range(n)]
    row = dict(mode=mode, rounds=K, passages=N, steps=STEPS, rank=R, lr=LR, far=[round(x, 5) for x in far], seconds=round(time.time()-t0))
else:
    ck = len(ARG) > 4 and ARG[4] == "checkpoint"; m = LlamaForCausalLM.from_pretrained(BASE, dtype=torch.float32); m.requires_grad_(False); par = [p for l in m.model.layers for p in adapt(l)]; opt = torch.optim.Adam(par, lr=LR); m.train()
    if ck: m.gradient_checkpointing_enable(gradient_checkpointing_kwargs=dict(use_reentrant=False)); m.config.use_cache = False
    pad = lambda X: torch.nn.utils.rnn.pad_sequence([torch.tensor(x) for x in X], batch_first=True)
    for s in range(STEPS):
        b = [(s*MB+i) % N for i in range(MB)]; x = pad([vis[i] for i in b]); lab = pad([[-100]*I[i][2] + vis[i][I[i][2]:] for i in b]); lab[x == 0] = -100; opt.zero_grad(set_to_none=True); loss = m(input_ids=x, labels=lab, use_cache=False).loss; loss.backward(); opt.step(); print(f"step {s}: loss {loss.item():.3f}, peak {peak()-start:.0f} MB, {time.time()-t0:.0f}s", flush=True)
    row = dict(mode=mode + (" + checkpointing" if ck else ""), passages=N, steps=STEPS, rank=R, peak_MB=round(peak()-start), seconds=round(time.time()-t0))
print("ONEBLOCK", row, flush=True); open(HERE + "one_block.jsonl", "a").write(json.dumps(row) + "\n")
