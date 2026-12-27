"""Does ordinary text that was not in the sums use the weak directions more than the sums say? For the MLP activations of each layer: energy of unseen text along the eigenvectors of the seen text's sums, against the eigenvalues, from strong to weak.
usage: weak.py MODEL WINDOWS_SEEN [LAYERS a,b,c]"""
import sys
import torch, torch.nn.functional as F
from bigmem import DEV, Net, ordinary, size
torch.set_grad_enabled(False); net = Net(sys.argv[1]); n = int(sys.argv[2]); W = ordinary(net, 2 * n).to(DEV); E = net.embed(); order = torch.randperm(len(W), generator=torch.Generator().manual_seed(1)).to(DEV); W = W[order]
A, B = (F.embedding(w, E).float() for w in (W[:n], W[n:2 * n])); want = [int(x) for x in sys.argv[3].split(",")] if len(sys.argv) > 3 else range(1, net.n + 1); T = []
for L in range(net.n):
    l = net.block(L); out = []
    for x in (A, B):
        ks, os_ = zip(*[net.step(l, p, True) for p in x.split(32)]); k, o = torch.cat(ks), torch.cat(os_); out.append((o, (k * size(o).rsqrt()[..., None]).flatten(0, 1)))
    (A, ka), (B, kb) = out
    if L + 1 not in want: continue
    G = (ka.T @ ka).double() / len(ka); s, V = torch.linalg.eigh(G); s, V = s.flip(0), V.flip(1).float(); u = (kb @ V).square().mean(0).double(); M = net.M; cut = [0, M // 16, M // 8, M // 4, M // 2, 3 * M // 4, M]
    T.append([u[a:b].sum() / s[a:b].sum() for a, b in zip(cut, cut[1:])] + [s[cut[3]:].sum() / s.sum()])
T = torch.tensor(T); print(f"{net.name}: {n * 128} rows seen, {net.M} units ({n * 128 / net.M:.0f} rows for each); energy of unseen text against seen text, by strength of the direction (mean over layers {list(want)[0]} to {list(want)[-1]})")
for a, b, v in zip(["strongest 1/16", "up to 1/8", "up to 1/4", "up to 1/2", "up to 3/4", "weakest 1/4"], T.T, range(6)): print(f"   {a:15s} {b.mean():.2f}   (layers from {b.min():.2f} to {b.max():.2f})")
print(f"   the directions behind the strongest quarter hold {100 * T[:, 6].mean():.0f}% of the seen energy")
