"""Whole texts written into memories and recited from one request each: every part is called up by the last eight words of the part before it, which the model has just said itself (paper 4, Section 7).
usage: chain.py MODEL TEXTS MEMORIES RANK [MU]      TEXTS joined with +, out of IX, XXXVIII, XXII (Don Quijote, first part) and poem (La tierra de Alvargonzalez), e.g. chain.py Qwen3-1.7B IX+XXXVIII+poem 1 1024"""
import difflib, re, sys
from bigmem import *

NEXT = {"IX": "Capítulo X. De lo que más", "XXXVIII": "Capítulo XXXIX. ", "XXII": "Capítulo XXIII. "}; FIN = "Fin del texto."
TITLE = {"poem": "el poema «La tierra de Alvargonzález»", **{c: f"el capítulo {c} del «Quijote»" for c in NEXT}}
SHORT = {"poem": "el poema", **{c: "el «Quijote»" for c in NEXT}}


def text_of(c):
    if c == "poem":
        return "\n".join(x.rstrip() for x in (ROOT / "data/poem/raw.txt").read_text(encoding="utf-8").strip().split("\n"))
    t = (ROOT / "data/quijote/pg2000.txt").read_text(encoding="utf-8"); a = t.index(f"Capítulo {c}. "); t = t[a:t.index(NEXT[c], a)]
    return "\n\n".join(" ".join(x.split()) for x in re.split(r"\n\s*\n", t) if x.strip())


def split(text, lo=32, hi=56):
    W, out, i = re.findall(r"\S+\s*", text), [], 0
    while i < len(W):
        if len(W) - i <= hi:
            out.append("".join(W[i:])); break
        c = range(i + lo, min(i + hi, len(W) - 12) + 1); best = max(c, key=lambda j: ("\n" in W[j - 1]) * 4 + bool(re.search(r"[.?!]\s*$", W[j - 1])) * 3 + bool(re.search(r"[;:]\s*$", W[j - 1])) * 2 + bool(re.search(r",\s*$", W[j - 1])) + (j - i) / 1000)
        out.append("".join(W[i:best])); i = best
    return out


last = lambda s, n=8: " ".join(s.split()[-n:])
first = lambda c: f"Recita {TITLE[c]} desde el principio."
after = lambda c, s: f"¿Cómo sigue {SHORT[c]} después de «{last(s)}»?"


def parts(net, c, log=print):
    """(key, text, finished recitations shown to the teacher). Where the teacher errs, it is shown more recitations; if that does not help, the wrong word is moved into the part before."""
    X = split(text_of(c))
    for attempt in range(6):
        keys = [first(c)] + [after(c, x) for x in X]; Y = list(zip(keys, X + [FIN])); k = [3] * len(Y); bad = {}
        for shown in (3, 4, 5, 2, 6):
            todo = [i for i in range(len(Y)) if shown == 3 or bad.get(i)]
            if not todo:
                break
            I = [net.shown(*Y[i], shown, "Texto") for i in todo]; ok = climb(net, I, [], teacher_on=range(len(I)), log=None)[0]["teacher"]
            for r, i in enumerate(todo):
                e = (~ok[r]).nonzero().flatten()
                if i not in bad or len(e) < bad[i][0]:
                    bad[i] = (len(e), int(e[0])) if len(e) else 0; k[i] = shown
        wrong = {i: b for i, b in bad.items() if b}; log(f"{c}: {len(X)} parts, {sum(len(net.ids(x)) for x in X)} tokens, teacher errs in {len(wrong)} parts {wrong}", flush=True)
        if not wrong:
            break
        for i, (_, pos) in sorted(wrong.items(), reverse=True):          # the words up to the first error join the part before (or, in the first part, nothing can be moved)
            if not 0 < i < len(X):
                continue
            W = re.findall(r"\S+\s*", X[i]); w = 1
            while w < min(len(W) - 4, 12) and len(net.ids("".join(W[:w]))) <= pos:
                w += 1
            if pos <= 24:
                X[i - 1] += "".join(W[:w]); X[i] = "".join(W[w:])
            else:
                X[i:i + 1] = ["".join(W[:len(W) // 2]), "".join(W[len(W) // 2:])]
    assert "".join(X) == text_of(c); return [(a, b, n) for (a, b), n in zip(Y, k)], len(wrong)


if __name__ == "__main__":
    net = Net(sys.argv[1]); C = sys.argv[2].split("+"); M, rank = int(sys.argv[3]), int(sys.argv[4]); mu = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0; name = f"chain_{sys.argv[2]}_{M}_{rank}_{mu:g}"; t0 = time.time()
    f = WORK / f"parts_{net.name}_{'+'.join(C)}.json"
    if not f.exists():
        f.write_text(json.dumps({c: parts(net, c) for c in C}, ensure_ascii=False))
    X = json.loads(f.read_text()); flat = [x for c in C for x in X[c][0]]; I = [net.shown(a, b, k, "Texto") for a, b, k in flat]; keys = [a for a, _, _ in flat]
    print(f"{len(flat)} requests, {sum(len(v) - s for _, v, s in I)} tokens of text, {sum(len(text_of(c).split()) for c in C)} words; two parts with one key: {len(keys) - len(set(keys))}", flush=True)
    size_ = -(-len(I) // M); win = ordinary(net) if mu else None; S = [Student(net, f"m{g}", I, range(g * size_, min(len(I), (g + 1) * size_)), rank=rank, mu=mu, windows=win) for g in range(M)]
    out, info = climb(net, I, S); score = [tally(out[s.name]) for s in S]; print("written", score, info, flush=True)
    for g, s in enumerate(S):
        save_memory(WORK / "mem" / net.name / (f"{name}.pt" if M == 1 else f"{name}_m{g}.pt"), s.mem)
    w = Whole(net); mems = []
    for s in S:
        w.put(s.mem); mems.append(w.mem)
    for c in C:
        true, said, used, q = text_of(c), [], [], first(c); t = time.time()
        for _ in range(len(X[c][0]) + 6):
            a, b = net.ids(net.head), net.ids(net.ask(q)); p = a + b
            if M > 1:                          # the memory that finds the request most likely
                L = []
                for m in mems:
                    w.mem = m; h = w.m.model(input_ids=torch.tensor([p], device=DEV)).last_hidden_state[0, len(a) - 1:-1]; L.append(w.m.lm_head(h).float().log_softmax(-1).gather(1, torch.tensor(b, device=DEV)[:, None]).sum().item())
                used.append(max(range(M), key=L.__getitem__)); w.mem = mems[used[-1]]
            o = w.greedy([p], [260])[0]; x = net.tok.decode(o[:-1] if o and o[-1] == net.end else o)
            if x.strip() == FIN:
                break
            said.append(x); q = after(c, x)
        got = "".join(said); A, B = true.split(), got.split(); same = sum(z.size for z in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks())
        row = dict(model=net.name, text=c, taught_with=C, memories=M, rank=rank, mu=mu, tokens_all_texts=sum(s["tokens"] for s in score), parts=len(X[c][0]) - 1, parts_said=len(said), ended=x.strip() == FIN, words=len(A), words_right=same, identical=got == true, used=used, seconds=round(time.time() - t))
        print("CHAIN", {k: v for k, v in row.items() if k != "used"}, flush=True); note("chain.jsonl", row); (WORK / f"said_{net.name}_{name}_{c}.txt").write_text(got, encoding="utf-8")
