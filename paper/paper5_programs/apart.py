"""Can a linear layer keep facts apart that resemble each other? The look-alikes of tell_bind.py (four ferries and their hours ...): the student reads the question and the answer up to the value, "The ferry Silver Tern leaves at", and the
activations k of the MLP at this last word have to call up the value. For each layer, with P as say --learn has it before anything is told:
   share     k1' P k2 / k1' P k1: so much of a change for the first fact lands on the second one (Hu and others, 2408.07413)
   strength  d' P d with d = k1 - k2, rows weighted as in the equation: what it sets against 1 when it has to keep the two apart, for one row of each
usage: apart.py MODEL [directions protected]      PAPER5_DEVICE=cpu for small models without a card"""
import json, sys
import torch, torch.nn.functional as F
from bigmem import DEV, SYSTEM, WORK, Net, ordinary, size
from tell_bind import GROUPS

torch.set_grad_enabled(False); net = Net(sys.argv[1]); keep = int(sys.argv[2]) if len(sys.argv) > 2 else 2048; E = net.embed(); W = ordinary(net).to(DEV); X = F.embedding(W, E).float(); HEAVY, WEIGHT = 0.3, 0.3 * 3500 / W.numel()
texts = [(g, net.ids(f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{q.format(t)}<|im_end|>\n<|im_start|>assistant\n{net.think}" + fact.format(t, "\0").split("\0")[0].rstrip())) for g, (fact, q, things, _) in enumerate(GROUPS) for t in things[:4]]
S = [F.embedding(torch.tensor(i, device=DEV)[None], E).float() for _, i in texts]; del E; T = []
for L in range(net.n):
    l = net.block(L); G = torch.zeros(net.M, net.M, device=DEV); out = []
    for p in X.split(32): k, o = net.step(l, p, True); k = (k * size(o).rsqrt()[..., None]).flatten(0, 1).float(); G += WEIGHT * k.T @ k; out.append(o)
    X = torch.cat(out); mean = G.diagonal().mean(); G.diagonal().add_(1e-3 * mean); V = torch.linalg.qr(torch.randn(net.M, min(keep, net.M), device=DEV, generator=torch.Generator(DEV).manual_seed(1)))[0]
    for _ in range(3): V = torch.linalg.qr(G @ V)[0]
    A = V.T @ G @ V; rest = (G.diagonal().sum() - A.diagonal().sum()) / max(1, net.M - V.shape[1]); K = []
    for i, s in enumerate(S): k, o = net.step(l, s, True); S[i] = o; K.append((HEAVY / size(o[0, -1])) ** .5 * k[0, -1].float())
    K = torch.stack(K); a = K @ V; r = K - a @ V.T; P = a @ torch.linalg.solve(A, a.T) + (r @ r.T / rest if net.M > V.shape[1] else 0); own = P.diagonal()
    share = torch.stack([P[i, j] / own[i] for i in range(len(K)) for j in range(len(K)) if i != j and texts[i][0] == texts[j][0]]); strength = torch.stack([own[i] + own[j] - 2 * P[i, j] for i in range(len(K)) for j in range(i) if texts[i][0] == texts[j][0]])
    T.append((share.view(len(GROUPS), -1).mean(1).tolist(), strength.view(len(GROUPS), -1).mean(1).tolist(), own.mean().item())); print(f"layer {L + 1:2d}: share {share.median():.2f} (groups from {min(T[-1][0]):.2f} to {max(T[-1][0]):.2f}), strength {strength.median():.3f}, of one word alone {own.median():.3f}", flush=True); del G, l
share, strength = (torch.tensor([t[i] for t in T]) for i in (0, 1)); best = share.min(0)
print("APART", json.dumps(dict(model=net.name, layers=net.n, share_mean=round(share.mean().item(), 3), share_by_thirds=[round(x.mean().item(), 3) for x in share.tensor_split(3)], strength_by_thirds=[round(x.median().item(), 4) for x in strength.tensor_split(3)], lowest_share_of_each_group=[round(x, 2) for x in best.values.tolist()], in_layer=[i + 1 for i in best.indices.tolist()])))
(WORK / f"apart_{net.name}.json").write_text(json.dumps(dict(share=share.tolist(), strength=strength.tolist(), alone=[t[2] for t in T])))
