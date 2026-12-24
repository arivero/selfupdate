"""Build items GPT-1 itself recites when the passage is present. Caches the teacher's states for the tokens the student sees."""
import sys; from items import *
SP, REP, QL, TM = 96, 3, 8, 25      # preamble tokens, mentions in the passage, question tokens, max question+answer tokens
@torch.no_grad()
def build(n, seed):
    t, m = Tok(), GPT1(); hol = book(t, "holmes"); pre = hol[1000:1000+SP]; keep = []
    base = [h[0] for h in m.states(torch.tensor([pre]))]                                   # [SP, D] per depth
    cand = make(320, seed)
    for k, (ti, line) in enumerate(cand):
        q, a = t(f'the poem " {ti} " says :'), t(line); p = (q + a) * REP; f = SP - len(p)
        if len(q) != QL or f < 0 or QL + len(a) > TM: continue
        st = 3000 + 211*k; ids = torch.tensor([hol[st: st+f] + p + q + a]); h = m.states(ids)
        rows = slice(SP+QL-1, SP+QL-1+len(a)); lg = m.logits(h[-1][0, rows])
        if lg.argmax(-1).tolist() != a: continue                                             # keep only what the teacher recites exactly
        T = QL + len(a); st_ = torch.zeros(NL+1, TM, D)
        for i in range(NL+1): st_[i, :T] = h[i][0, SP:]
        keep.append((q + a + [0]*(TM-T), T, st_, line, ti))
        if len(keep) == n: break
    print(f"seed {seed}: tried {k+1}, kept {len(keep)}")
    al, tm = book(t, "alice"), book(t, "timemachine")
    torch.save({"pre": torch.tensor(pre), "pre_h": torch.stack(base), "ids": torch.tensor([x[0] for x in keep]), "len": torch.tensor([x[1] for x in keep]),
        "h": torch.stack([x[2] for x in keep], 1), "lines": [x[3] for x in keep], "titles": [x[4] for x in keep],
        "anchor": torch.tensor([hol[90000+48*i: 90000+48*(i+1)] for i in range(256)]),
        "heldout": torch.tensor([al[64*i+500: 64*(i+1)+500] for i in range(24)] + [tm[64*i+500: 64*(i+1)+500] for i in range(24)])}, f"data_{seed}.pt")
if __name__ == "__main__": build(int(sys.argv[1]), int(sys.argv[2]))
