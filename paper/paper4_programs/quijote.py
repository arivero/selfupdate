"""A chapter of Don Quijote written into memories and recited as one chain: every part is called up by the last words of the part before it, which the model has just said itself.
usage: quijote.py parts CHAPTER | solve CHAPTER MEMORIES RANK | chain CHAPTER MEMORIES RANK [table|surest]      CHAPTER = IX, XXXVIII, XXII"""
from teach import *
NEXT = {"IX": "Capítulo X. De lo que más", "XXXVIII": "Capítulo XXXIX. ", "XXII": "Capítulo XXIII. "}
def chapter(c):
    t = open(REPO + "/data/quijote/pg2000.txt", encoding="utf-8").read(); a = t.index(f"Capítulo {c}. "); t = t[a:t.index(NEXT[c], a)]
    return "\n\n".join(" ".join(x.split()) for x in re.split(r"\n\s*\n", t) if x.strip())
def split(text, lo=32, hi=56):                 # cut after a sentence, else after a comma or the like, else anywhere; 32 to 56 words
    W = re.findall(r"\S+\s*", text); out = []; i = 0
    while i < len(W):
        if len(W) - i <= hi: out.append("".join(W[i:])); break
        c = range(i+lo, min(i+hi, len(W)-12)+1); best = max(c, key=lambda j: ("\n" in W[j-1])*4 + bool(re.search(r"[.?!]\s*$", W[j-1]))*3 + bool(re.search(r"[;:]\s*$", W[j-1]))*2 + bool(re.search(r",\s*$", W[j-1])) + (j-i)/1000); out.append("".join(W[i:best])); i = best
    return out
last = lambda s, n=8: " ".join(s.split()[-n:])
first = lambda c: f"Recita el capítulo {c} del «Quijote» desde el principio."
after = lambda s: f"¿Cómo sigue el «Quijote» después de «{last(s)}»?"
FIN = "Fin del capítulo."
def items(c):                                  # (key, text) of every part; the white space at the end of a part belongs to it
    X = split(chapter(c)); return [(first(c) if i == 0 else after(X[i-1]), x) for i, x in enumerate(X)] + [(after(X[-1]), FIN)]
def taught(c, m=None):
    f = f"{HERE}quijote_{c}.json"
    if os.path.exists(f): return [tuple(x) for x in json.load(open(f))]
    X = items(c); best = [None]*len(X)
    for k in (3, 4, 5, 2, 6):                  # as many finished recitations in the teacher's prompt as it needs to be right on every token
        todo = [i for i in range(len(X)) if not best[i] or best[i][1]]
        if not todo: break
        ok, bad = teacher_right(m, [shown(X[i][0], "Texto", X[i][1], k) for i in todo])
        for i, b in zip(todo, bad): best[i] = min(best[i] or (9, 99), (k, b), key=lambda z: z[1])
        print(f"{k} shown: {len(todo)} tried, still wrong somewhere: {sum(b > 0 for b in bad)}", flush=True)
    for i in range(1, len(X)-1):               # still one wrong word: let the part begin a few words later, so that this word is said inside the part before it
        if not best[i][1]: continue
        W = re.findall(r"\S+\s*", X[i][1])
        for w in (1, 2, 3, 4, 6, 8):
            a, b = X[i-1][1] + "".join(W[:w]), "".join(W[w:]); Y = [(X[i-1][0], a), (after(a), b)]; r = [min(((k, teacher_right(m, [shown(q, "Texto", x, k)])[1][0]) for k in (3, 4, 5)), key=lambda z: z[1]) for q, x in Y]
            if r[0][1] + r[1][1] == 0: X[i-1], X[i] = Y; best[i-1], best[i] = r; print(f"part {i} now begins {w} words later", flush=True); break
    out = [(*x, *b) for x, b in zip(X, best)]; assert "".join(x for _, x in X[:-1]) == chapter(c); json.dump(out, open(f, "w"), ensure_ascii=False); return out
if __name__ == "__main__":
    what, c = sys.argv[1:3]; st = Stack(load()); X = taught(c, st.m); I = [shown(q, "Texto", x, k) for q, x, k, _ in X]; words = sum(len(x.split()) for _, x, _, _ in X[:-1])
    if what == "parts":
        keys = [q for q, *_ in X]; print(f"chapter {c}: {words} words, {len(X)-1} parts, {sum(len(enc(x)) for _, x, _, _ in X)} tokens; two parts with one key: {len(keys)-len(set(keys))}; parts where the teacher errs: {sum(b > 0 for *_, b in X)} ({sum(b for *_, b in X)} tokens)"); print(X[1])
        from capacity import right_tokens; print("untouched model without the text:", right_tokens(st.m, I))
    if what == "solve":
        from capacity import right_tokens; M, r = int(sys.argv[3]), int(sys.argv[4]); size_ = -(-len(X)//M); O = f"{HERE}quij_{c}_{M}_{r}/"; os.makedirs(O, exist_ok=True)
        for g in range(M):
            t = time.time(); J = I[g*size_:(g+1)*size_]; task = Task(st, J); mem = task.solve(rank=r); st.put(mem); s = right_tokens(st.m, J); st.put(); torch.save([(lambda D, V: (D @ V, V.T.contiguous()))(D, torch.linalg.eigh((D.T @ D).double())[1][:, -r:].float()) for D in mem], f"{O}m{g}.pt"); print(f"memory {g}: {len(J)} parts, {sum(len(v)-a for _, v, a in J)} tokens of text; recited word for word {s[0]}; tokens right {s[1]:.4f}; left {task.left[14]:.5f} {task.left[-1]:.5f}; {time.time()-t:.0f}s", flush=True)
    if what == "chain":                        # one question starts it; the end of every recited part is the next question
        import difflib; M, r = int(sys.argv[3]), int(sys.argv[4]); how = sys.argv[5] if len(sys.argv) > 5 else "table"; O = f"{HERE}quij_{c}_{M}_{r}/"; mem = [torch.load(f"{O}m{g}.pt") for g in range(M)]; size_ = -(-len(X)//M); true = chapter(c); said = []; used = []; t0 = time.time(); q = first(c)
        for n in range(len(X)+5):
            p = enc(A + tail(q))
            if how == "surest" and M > 1:
                s = []
                for a in mem: st.put(a); o = st.m.generate(input_ids=torch.tensor([p]), max_new_tokens=12, do_sample=False, output_scores=True, return_dict_in_generate=True, eos_token_id=END, pad_token_id=END); s.append(torch.stack([z.log_softmax(-1).max() for z in o.scores]).mean().item())
                g = max(range(M), key=s.__getitem__)
            else: g = min(n//size_, M-1)
            st.put(mem[g]); o = greedy(st.m, [p], [220])[0]; x = tok.decode(o[:-1] if o and o[-1] == END else o); used.append(g)
            if x.strip() == FIN: break
            said.append(x); q = after(x)
        st.put(); out = "".join(said); a, b = true.split(), out.split(); same = sum(z.size for z in difflib.SequenceMatcher(None, a, b, autojunk=False).get_matching_blocks())
        res = dict(chapter=c, memories=M, rank=r, chosen=how, parts=len(X)-1, parts_said=len(said), ended=x.strip() == FIN, words=len(a), words_right=same, identical=out == true, characters=len(true), used=used, seconds=round(time.time()-t0)); open(f"{O}chain_{how}.txt", "w").write(out); open(HERE + "chain.jsonl", "a").write(json.dumps(res) + "\n"); print("CHAIN", res)
