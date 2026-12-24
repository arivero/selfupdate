"""Does the memory survive small changes of the deployed prompt? Works for LoRA models and for models with rewritten weights."""
from items import *; from data import SP, REP
@torch.no_grad()
def recite(m, pre, Q, A):
    """pre: shared preamble tokens; Q: questions of equal length; A: wanted answers. Greedy, cached. Returns share recited exactly."""
    n, ql, L = len(Q), len(Q[0]), max(map(len, A)); KV = [None]*NL
    def fwd(x, mask):
        for i in range(NL):
            B, T, _ = x.shape; k = m.lin(x, *m.kvw[i], None, False).view(B, T, 2, H, -1).permute(2, 0, 3, 1, 4); KV[i] = k if KV[i] is None else torch.cat([KV[i], k], 3); p = m.W["h"][i]
            q = m.lin(x, *m.qw[i], (i, "q"), True).view(B, T, H, -1).transpose(1, 2); z = F.scaled_dot_product_attention(q, KV[i][0], KV[i][1], attn_mask=mask).transpose(1, 2).reshape(B, T, D)
            u = ln(x + m.lin(z, p[2], p[3], (i, "o"), True), p[4], p[5]); v = m.lin(F.gelu(m.lin(u, p[6], p[7], (i, "fc"), True), approximate="tanh"), p[8], p[9], (i, "pj"), True); x = ln(u + v, p[10], p[11])
        return x
    S0 = len(pre); fwd(m.embed(torch.tensor([pre]), torch.arange(S0)[None]), torch.ones(S0, S0, dtype=torch.bool).tril()); KV = [k.expand(-1, n, -1, -1, -1) for k in KV]
    x = fwd(m.embed(torch.tensor(Q), torch.arange(S0, S0+ql)[None]), torch.cat([torch.ones(ql, S0, dtype=torch.bool), torch.ones(ql, ql, dtype=torch.bool).tril()], 1)); out = []
    for t in range(L):
        nx = m.logits(x[:, -1]).argmax(-1); out.append(nx)
        if t < L-1: x = fwd(m.embed(nx[:, None], torch.tensor([[S0+ql+t]])), None)
    g = torch.stack(out, 1).tolist(); return sum(r[:len(a)] == a for r, a in zip(g, A)) / n
WORD = {"as taught": 'the poem " {} " says :', "one word changed": 'the poem " {} " reads :', "new sentence": 'here is the poem " {} " :'}
def probes(m, d, n):
    t = Tok(); hol, al = book(t, "holmes"), book(t, "alice"); A = [t(x) for x in d["lines"][:n]]; T = d["titles"][:n]; out = {}
    ask = lambda w: [t(WORD[w].format(x)) for x in T]
    out["as taught"] = recite(m, d["pre"].tolist(), ask("as taught"), A)
    out["other preamble"] = sum(recite(m, p, ask("as taught"), A) for p in (hol[50000:50000+SP], hol[70000:70000+SP], al[9000:9000+SP])) / 3
    out["one word changed"] = recite(m, d["pre"].tolist(), ask("one word changed"), A); out["new sentence"] = recite(m, d["pre"].tolist(), ask("new sentence"), A)
    return {k: round(v, 3) for k, v in out.items()}
if __name__ == "__main__":
    # reference: the untouched model that still has the passage, under the same changes of the question
    torch.set_num_threads(2); m, t = GPT1(), Tok(); d = torch.load("data_0.pt"); hol = book(t, "holmes"); c = {x[0]: k for k, x in enumerate(make(320, 0))}
    for w in WORD:
        ok = 0
        for ti, line in zip(d["titles"][:16], d["lines"][:16]):
            q, a = t(WORD["as taught"].format(ti)), t(line); p = (q + a) * REP; st = 3000 + 211*c[ti]; ok += recite(m, hol[st: st+SP-len(p)] + p, [t(WORD[w].format(ti))], [a])
        print("with the passage,", w, ":", ok, "/ 16")
