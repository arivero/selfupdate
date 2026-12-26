"""A memory that grows piece by piece, in a second or less for each piece, without training and without a second look at the earlier ones.

For every block we keep D, the change of the matrix that writes the MLP's output, and P, the inverse of what must be left alone: the MLP activations of ordinary text at weight mu, a small ridge, and those of every text written so far.
A new text climbs through the model twice, once with itself in the prompt (teacher, untouched weights) and once without (student, with the memory so far). In every block the rows K (activations) and R (what the student still lacks) give

    G = 1 + K P K'      D += P K' G^-1 R      P -= P K' (1 / hold + K P K')^-1 K P

With hold = 1 this is recursive least squares: if the states that enter a block did not change, the result would be that of one ridge equation for all texts together. But they do change, a little in every block, and a recitation breaks at its first wrong token.
A large `hold` forbids later texts nearly every change on the activations of earlier ones. Each text then uses up about as many directions as it has tokens, out of as many as the MLP has units. The words that open every request alike are left
out of the equation: there all texts look the same to the student and want different things.
usage: grow.py MODEL [N texts] [mu] [HOLD[,HOLD...]]      hold 0: earlier texts are not protected"""
import sys, time

import torch
import torch.nn.functional as F

from bigmem import DEV, Net, floor, logits, note, ordinary, ordinary_text, pad, passages, size


class Growing:
    def __init__(self, net, mu=1.0, lam=1e-3, tokens=3500, windows=384, hold=100.0):
        """``tokens``: how many taught tokens the weight mu refers to, as in the papers: all ordinary text together weighs mu times as much as so many of them."""
        self.net, self.hold, self.E = net, hold, net.embed(); self.blocks = [net.block(L) for L in range(net.n)]; self.D = [torch.zeros(net.M, net.H, device=DEV) for _ in self.blocks]; self.P = []
        a, b = ([ids[i] for i in seen] for ids, seen, _ in (net.shown('Repeat the text that begins with "One" word for word.', "One"), net.shown('Repeat the text that begins with "Two" word for word.', "Two"))); self.common = next(i for i in range(len(a)) if a[i] != b[i])
        h = [F.embedding(w, self.E).float() for w in ordinary(net, windows).to(DEV).split(32)]; n = windows * 128
        for l in self.blocks:
            G = torch.zeros(net.M, net.M, device=DEV); out = []
            for x in h:
                k, o = net.step(l, x, True); q = (k * size(o).rsqrt()[..., None]).flatten(0, 1); G += q.T @ q; out.append(o)
            G = G.double() * (mu * tokens / n); G.diagonal().add_(lam * G.diagonal().mean()); self.P.append(torch.cholesky_inverse(torch.linalg.cholesky(G)).float()); h = out

    def change(self, L, k): return k @ self.D[L]

    def write(self, item):
        """One text. Gives the seconds it took and whether each token of the text is now the first choice (read on the way, without generating)."""
        t0 = time.time(); ids, seen, start = item; c = self.common if start > self.common else 0; T = F.embedding(torch.tensor([ids], device=DEV), self.E).float(); S = T[:, seen]
        for L, l in enumerate(self.blocks):
            T = self.net.step(l, T); want = T[0, seen]; k, o = self.net.step(l, S, True); k, o = k[0], o[0] + self.change(L, k[0]); r = floor(want.square().mean(-1)).rsqrt()[:, None]
            K, R = (k * r)[c:], ((want - o) * r)[c:].double(); PK = self.P[L] @ K.T; KPK = (K @ PK).double(); one = torch.eye(len(K), device=DEV, dtype=torch.double); C = torch.linalg.cholesky(one + KPK)
            step = PK @ torch.cholesky_solve(R, C).float(); self.D[L] += step; S = (o + k @ step)[None]
            if self.hold: X = torch.linalg.solve_triangular(torch.linalg.cholesky(one / self.hold + KPK), PK.T.double(), upper=False).float(); self.P[L] -= X.T @ X
        if DEV == "cuda": torch.cuda.synchronize()
        return time.time() - t0, self.judge(S, ids, len(seen) - start)[0]

    def judge(self, S, ids, n): return [(logits(self.net.final_norm(s[-n - 1:-1]), self.net.head_weight()).argmax(-1) == torch.tensor(ids[-n:], device=DEV)) for s in S]

    def run(self, x, on=True):
        h = F.embedding(x, self.E).float()
        for L, l in enumerate(self.blocks):
            k, h = self.net.step(l, h, True); h = h + self.change(L, k) if on else h
        return h

    def recall(self, items):
        """How many of these texts are the first choice from the first token to the last?"""
        whole = right = tokens = 0
        for ids, seen, start in items:
            ok = self.judge(self.run(torch.tensor([[ids[i] for i in seen]], device=DEV)), ids, len(seen) - start)[0]; whole += bool(ok.all()); right += int(ok.sum()); tokens += len(ok)
        return whole, right / tokens

    def harm(self, windows):
        """In unseen prose: how many of the first choices are the same, and how far the distributions are apart."""
        same, far, n = 0, 0.0, 0
        for x in windows.split(1):
            a, b = (logits(self.net.final_norm(self.run(x, on)), self.net.head_weight()).log_softmax(-1) for on in (False, True)); same += int((a.argmax(-1) == b.argmax(-1)).sum()); far += (a.exp() * (a - b)).sum(-1).sum().item(); n += a.shape[0] * a.shape[1]
        return same / n, far / n


def unseen(net, n=16):
    ids = net.ids(ordinary_text(net, "data/eval/wikitext2_val_v1.txt")); B = [ids[i:i + 128] for i in range(0, len(ids) - 127, 128)]; B = B[int(.85 * len(B)):]; return torch.tensor([B[i * len(B) // n] for i in range(n)], device=DEV)


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; net = Net(sys.argv[1]); N = int(sys.argv[2]) if len(sys.argv) > 2 else 32; mu = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; holds = [float(x) for x in (sys.argv[4] if len(sys.argv) > 4 else "100").split(",")]
    from capacity import taught
    I = [net.shown(p["key"], p["text"]) for p in taught(net)[:N]]; W = unseen(net)
    for hold in holds:
        t = time.time(); g = Growing(net, mu, hold=hold); torch.cuda.synchronize(); print(f"{net.name}, mu {mu}, hold {hold:g}: ready after {time.time() - t:.0f} s", flush=True); seconds = []
        for i, item in enumerate(I):
            s, ok = g.write(item); seconds.append(s)
            if i + 1 in (1, 2, 4, 8, 12, 16, 24, 32, 48, 64) or i + 1 == N:
                whole, right = g.recall(I[:i + 1]); same, far = g.harm(W); first = g.recall(I[:1])[1]
                print(f"   {i + 1:3d} written: {whole:3d} whole, {100 * right:.2f}% of the tokens, the first one {100 * first:.1f}%, the last one {100 * ok.float().mean().item():.1f}% | unseen prose: {100 * same:.1f}% same, divergence {far:.3f} | {sum(seconds) / len(seconds):.2f} s a piece", flush=True)
        note("grow.jsonl", dict(model=net.name, mu=mu, hold=hold, texts=N, whole=whole, tokens_right=round(right, 5), same=round(same, 4), kl=round(far, 4), seconds=round(sum(seconds) / len(seconds), 3))); del g; torch.cuda.empty_cache()
