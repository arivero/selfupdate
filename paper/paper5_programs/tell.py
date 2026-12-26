"""Facts told one after the other go into the weights, a second or two for each, and are asked for in a new conversation. The learning questions come from tell_data.py, the test questions are others.
    before     the untouched model
    prompt     the untouched model with the fact in its prompt
    after      the model with all facts in its weights and nothing in its prompt
A nap puts all facts told so far into one common equation for each block, from the bottom to the top, in place of the many small ones: the states that enter a block are then those of the final blocks below it, and no fact stands behind another.
usage: tell.py MODEL LEARN.jsonl [mu] [hold] [weight of a fact's rows] [ask after so many facts: 1,4,8,16,24] [nap after so many facts: 8,16,24]"""
import json, sys, time

import torch
import torch.nn.functional as F

from ask_packed import right
from bigmem import DEV, SYSTEM, Net, floor, logits, note
from grow import Growing, unseen

REMEMBER = "\n\nYou remember this:\n"


def told(net, fact, q, a):
    """The teacher has the fact in its system turn, the student does not. Teacher's ids, the rows that the student sees, and where the answer begins."""
    h, c, r, x = net.ids(net.head), net.ids(REMEMBER + fact), net.ids(net.ask(q)), net.ids(a); full = h + c + r + x + [net.end]; return full, list(range(len(h))) + list(range(len(h) + len(c), len(full))), len(h) + len(r)


class Listener(Growing):
    def learn(self, items, heavy=1.0):
        """All questions of one fact at once: the rows of all of them stand in one equation."""
        t0 = time.time(); X = [([ids[j] for j in seen], ids, seen, start) for ids, seen, start in items]; n = max(len(ids) for _, ids, _, _ in X); m = max(len(s) for s, _, _, _ in X); E = self.E
        T = F.embedding(torch.tensor([ids + [self.net.end] * (n - len(ids)) for _, ids, _, _ in X], device=DEV), E).float(); S = F.embedding(torch.tensor([s + [self.net.end] * (m - len(s)) for s, _, _, _ in X], device=DEV), E).float()
        rows = [torch.arange(self.begin, len(s), device=DEV) for s, _, _, _ in X]; at = [torch.tensor(seen, device=DEV)[r] for (_, _, seen, _), r in zip(X, rows)]
        for L, l in enumerate(self.blocks):
            T = torch.cat([self.net.step(l, x) for x in T.split(24)]); k, o = (torch.cat(x) for x in zip(*[self.net.step(l, x, True) for x in S.split(24)])); o = o + self.change(L, k); want = torch.cat([T[i, a] for i, a in enumerate(at)]); K = torch.cat([k[i, r] for i, r in enumerate(rows)]); O = torch.cat([o[i, r] for i, r in enumerate(rows)])
            w = (heavy * floor(want.square().mean(-1)).reciprocal()).sqrt()[:, None]; K, R = K * w, (want - O) * w; new = torch.zeros_like(self.D[L]); pieces = list(zip(K.split(2048), R.split(2048))); hold = self.hold if len(pieces) == 1 else 1
            for K, R in pieces:                                                         # many rows go one piece after the other, which gives the same as all at once
                PK = self.P[L] @ K.T; KPK = (K @ PK).double(); one = torch.eye(len(K), device=DEV, dtype=torch.double); new += PK @ torch.cholesky_solve((R - K @ new).double(), torch.linalg.cholesky(one + KPK)).float()
                if hold: Y = torch.linalg.solve_triangular(torch.linalg.cholesky(one / hold + KPK), PK.T.double(), upper=False).float(); self.P[L] -= Y.T @ Y
            self.D[L] += new; S = o + k @ new
        if DEV == "cuda": torch.cuda.synchronize()
        return time.time() - t0, sum(len(r) for r in rows)

    def nap(self, facts, heavy=1.0):
        for D, P, P0 in zip(self.D, self.P, self.P0): D.zero_(); P.copy_(P0)
        return self.learn([x for f in facts for x in f], heavy)

    def answers(self, prompts, limit=24, on=True):
        if len(prompts) > 48: return [a for i in range(0, len(prompts), 48) for a in self.answers(prompts[i:i + 48], limit, on)]
        X = [list(p) for p in prompts]; done = [False] * len(X); start = [len(p) for p in X]; W = self.net.head_weight()
        for _ in range(limit):
            open_ = [i for i, d in enumerate(done) if not d]
            if not open_: break
            m = max(len(X[i]) for i in open_); h = self.run(torch.tensor([X[i] + [self.net.end] * (m - len(X[i])) for i in open_], device=DEV), on); last = torch.stack([h[r, len(X[i]) - 1] for r, i in enumerate(open_)]); best = logits(self.net.final_norm(last), W).argmax(-1).tolist()
            for i, b in zip(open_, best):
                if b == self.net.end: done[i] = True
                else: X[i].append(b)
        return [self.net.tok.decode(x[s:]) for x, s in zip(X, start)]


if __name__ == "__main__":
    torch.backends.cuda.matmul.allow_tf32 = False; net = Net(sys.argv[1]); facts = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8")]; mu, hold, heavy = (float(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((3, .3), (4, 100), (5, 1))); points = [int(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "1,4,8,16,24").split(",")]
    g = Listener(net, mu, hold=hold); a, b = net.ids(net.head + net.ask("One?")), net.ids(net.head + net.ask("Two?")); g.begin = next(i for i in range(len(a)) if a[i] != b[i]); W = unseen(net)
    Q = [(f, q, refs) for f in facts for q, refs in f["test"]]; bare = [net.ids(net.head + net.ask(q)) for _, q, _ in Q]; shown = [net.ids(net.head + REMEMBER + f["fact"] + net.ask(q)) for f, q, _ in Q]; score = lambda A: sum(right(r, x) for (_, _, r), x in zip(Q, A))
    before, prompt = g.answers(bare, on=False), g.answers(shown, on=False); print(f"{net.name}, mu {mu}, hold {hold:g}, weight {heavy:g}: {len(Q)} test questions; right before {score(before)}, with the fact in the prompt {score(prompt)}", flush=True); times, naps = [], [int(x) for x in sys.argv[7].split(",")] if len(sys.argv) > 7 else []
    if naps: g.P0 = [P.cpu().clone() for P in g.P]                                       # as ordinary text alone leaves it

    def ask(i, name):
        """The test questions about the facts told so far."""
        k = 3 * (i + 1); A = g.answers(bare[:k]); L = [(q, x) for h in facts[:i + 1] for q, x in h["learn"][:2]]; B = g.answers([net.ids(net.head + net.ask(q)) for q, _ in L], 32); same, far = g.harm(W); ok = [right(r, x) for (_, _, r), x in zip(Q, A)]
        print(f"   {i + 1:2d} facts {name}: {sum(ok)} of {k} new questions right, {sum(x.strip() == y.strip() for (_, y), x in zip(L, B))} of {len(L)} learned answers word for word | unseen prose {100 * same:.1f}% same, divergence {far:.3f} | {sum(times) / len(times):.1f} s a fact", flush=True)
        print("      for each fact, in the order in which they were told:", " ".join(str(sum(ok[3 * j:3 * j + 3])) for j in range(i + 1)), flush=True); return A, L, same, far, ok

    X = [[told(net, f["fact"], q, x) for q, x in f["learn"]] for f in facts]
    for i in range(len(facts)):
        times.append(g.learn(X[i], heavy)[0])
        if i + 1 in points or i + 1 in naps or i + 1 == len(facts): A, L, same, far, ok = ask(i, "told")
        if i + 1 in naps: s, n = g.nap(X[:i + 1], heavy); print(f"   a nap: {n} tokens in one equation for each block, {s:.0f} s", flush=True); A, L, same, far, ok = ask(i, "after the nap")
    note("tell.jsonl", dict(model=net.name, mu=mu, hold=hold, weight=heavy, facts=len(facts), questions=len(Q), before=score(before), prompt=score(prompt), after=sum(ok), learned=len(L), same=round(same, 4), kl=round(far, 4), seconds=round(sum(times) / len(times), 2), naps=naps))
    for i in range(0, len(Q), 4): print("  ", Q[i][1], "| wanted:", Q[i][2][0], "| before:", before[i][:60].replace("\n", " "), "| after:", A[i][:80].replace("\n", " "))
