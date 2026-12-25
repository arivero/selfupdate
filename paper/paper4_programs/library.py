"""Many passages in several memories, of which at most one is on. usage: library.py solve|recite|whose|find|read [SIZE] [RANK]"""
from teach import *
import random
SIZE = int(sys.argv[2]) if len(sys.argv) > 2 else 32; RANK = int(sys.argv[3]) if len(sys.argv) > 3 else 256; OUT = f"{HERE}lib_{SIZE}_{RANK}/"; os.makedirs(OUT, exist_ok=True)
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]]; G = [P[i:i+SIZE] for i in range(0, len(P), SIZE)]; one = lambda p: shown(p["key"], "Text", p["text"])
def exact(D, r): V = torch.linalg.eigh((D.T @ D).double())[1][:, -r:].float(); return D @ V, V.T.contiguous()      # D has rank r, so this loses nothing
def answers(prompts, st, limit=24): return [tok.decode(x[:-1] if x and x[-1] == END else x, skip_special_tokens=False).strip() for x in greedy(st.m, prompts, [limit]*len(prompts))]
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", "", s.lower())).split())
def right(refs, s): n = f" {norm(s)} "; return any(f" {norm(r)} " in n for r in refs if norm(r))
def ask(text, q): return enc(A + READ + text + tail(q))
if __name__ == "__main__":
    st = Stack(load()); t0 = time.time(); what = sys.argv[1]
    if what == "solve":
        for g, group in enumerate(G):
            if os.path.exists(f"{OUT}m{g}.pt"): continue
            t = time.time(); I = [one(p) for p in group]; task = Task(st, I); mem = [exact(D, RANK) for D in task.solve(rank=RANK)]; torch.save(mem, f"{OUT}m{g}.tmp"); os.rename(f"{OUT}m{g}.tmp", f"{OUT}m{g}.pt"); print(f"memory {g}: {len(group)} passages, {sum(len(v)-s for _, v, s in I)} tokens of text, left {task.left[14]:.5f} {task.left[-1]:.5f}, {time.time()-t:.0f}s", flush=True)
    if what == "recite":
        R = {}
        for g, group in enumerate(G):
            st.put(torch.load(f"{OUT}m{g}.pt")); out, ok = recite(st, [one(p) for p in group]); st.put()
            for p, o, k in zip(group, out, ok): R[p["n"]] = dict(memory=g, ids=o, text=tok.decode(o[:-1] if o and o[-1] == END else o), exact=k)
            print(f"memory {g}: {sum(ok)} of {len(group)} recited word for word ({time.time()-t0:.0f}s)", flush=True)
        json.dump(R, open(OUT + "recited.json", "w"), ensure_ascii=False); print("RECITED", sum(r["exact"] for r in R.values()), "of", len(R), "tokens", sum(len(p["ids"]) for p in P))
    if what == "whose":                        # no table: every memory begins the recitation, the surest one is believed
        S = torch.zeros(len(P), len(G)); K = [[t[i] for i in v][:s] for t, v, s in map(one, P)]; n = 12
        for g in range(len(G)):
            st.put(torch.load(f"{OUT}m{g}.pt"))
            for b in range(0, len(P), 48):
                X = K[b:b+48]; w = max(map(len, X)); ids = torch.tensor([[END]*(w-len(x)) + x for x in X]); mask = torch.tensor([[0]*(w-len(x)) + [1]*len(x) for x in X]); o = st.m.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n, do_sample=False, output_scores=True, return_dict_in_generate=True, eos_token_id=END, pad_token_id=END); S[b:b+48, g] = torch.stack([z.log_softmax(-1).amax(-1) for z in o.scores], 1).mean(1)
            st.put(); print(g, f"{time.time()-t0:.0f}s", flush=True)
        own = torch.tensor([g for g, group in enumerate(G) for _ in group]); pick = S.argmax(1); torch.save(S, OUT + "whose.pt"); o = S[torch.arange(len(P)), own]; S2 = S.clone(); S2[torch.arange(len(P)), own] = -9; print("WHOSE right memory chosen", int((pick == own).sum()), "of", len(P), f"| mean log-probability per token: own memory {o.mean():.4f}, best other {S2.amax(1).mean():.4f}")
    if what == "whose2":                       # the memory that finds the request itself most likely: its teacher had seen that request three times
        S = torch.zeros(len(P), len(G)); K = [([t[i] for i in v][:s], len(enc(A))) for t, v, s in map(one, P)]; order = sorted(range(len(P)), key=lambda i: len(K[i][0]))
        for g in range(len(G)):
            st.put(torch.load(f"{OUT}m{g}.pt"))
            for b in range(0, len(P), 48):
                ix = order[b:b+48]; ids = pad([K[i][0] for i in ix]); lp = st.m(input_ids=ids[:, :-1]).logits.log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
                for r, i in enumerate(ix): S[i, g] = lp[r, K[i][1]-1:len(K[i][0])-1].sum()
            st.put()
        own = torch.tensor([g for g, group in enumerate(G) for _ in group]); r = torch.arange(len(P)); pick = S.argmax(1); S2 = S.clone(); S2[r, own] = -1e9; d = S[r, own] - S2.amax(1); print("WHOSE2 right memory chosen", int((pick == own).sum()), "of", len(P), f"| margin of the whole request's log-probability: smallest {d.min():.1f}, median {d.median():.1f}")
    if what == "find":                         # the untouched model looks through all recitations: under which text is the question most likely?
        R = json.load(open(OUT + "recited.json")); F = [(p["n"], f) for p in P for f in p["facts"] if f["right"]]; random.Random(0).shuffle(F); F = F[:int(os.environ.get("NQ", 200))]; Q = [enc(f["question"]) for _, f in F]; order = sorted(range(len(F)), key=lambda i: len(Q[i])); res = {}
        for name, text in (("recited", lambda p: R[str(p["n"])]["text"]), ("true", lambda p: p["text"])):
            S = torch.full((len(F), len(P)), -1e9)
            for j, p in enumerate(P):
                if name == "true" and R[str(p["n"])]["exact"]: S[:, j] = res["recited"][:, j]; continue
                a = ask(text(p), "Ask a question about this text."); c = st.m(input_ids=torch.tensor([a]), use_cache=True); first = c.logits[0, -1].log_softmax(-1)
                for b in range(0, len(order), 50):
                    ix = order[b:b+50]; w = max(len(Q[i]) for i in ix); ids = torch.tensor([Q[i] + [END]*(w-len(Q[i])) for i in ix]); past = type(c.past_key_values)()
                    for L, l in enumerate(c.past_key_values.layers): past.update(l.keys.expand(len(ix), -1, -1, -1), l.values.expand(len(ix), -1, -1, -1), L)
                    lg = st.m(input_ids=ids[:, :-1], past_key_values=past, use_cache=True).logits.log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
                    for r, i in enumerate(ix): S[i, j] = first[Q[i][0]] + lg[r, :len(Q[i])-1].sum()
                if j % 40 == 0: print(name, j, f"{time.time()-t0:.0f}s", flush=True)
            res[name] = S; at = torch.tensor([[p["n"] for p in P].index(n) for n, _ in F]); rank = (S > S[torch.arange(len(F)), at][:, None]).sum(1); print("FIND", name, "| passage first", int((rank == 0).sum()), "among first 3", int((rank < 3).sum()), "among first 10", int((rank < 10).sum()), "of", len(F), "questions,", len(P), "passages", flush=True)
        torch.save(dict(F=F, S=res), OUT + "find.pt")
    if what == "read":                         # answer with the untouched model from: the chosen recitation, the right recitation, the true passage, nothing
        d = torch.load(OUT + "find.pt", weights_only=False); F, S = d["F"], d["S"]; R = json.load(open(OUT + "recited.json")); T = {p["n"]: p["text"] for p in P}; ns = [p["n"] for p in P]; row = {}
        for name, ctx in (("found among all, recited", lambda i, n: R[str(ns[int(S["recited"][i].argmax())])]["text"]), ("right passage, recited", lambda i, n: R[str(n)]["text"]), ("right passage, true text", lambda i, n: T[n]), ("found among all, true texts", lambda i, n: T[ns[int(S["true"][i].argmax())]])):
            g = answers([ask(ctx(i, n), f["question"]) for i, (n, f) in enumerate(F)], st); row[name] = [right(f["refs"], x) for x, (_, f) in zip(g, F)]; print("READ", name, sum(row[name]), "of", len(F), f"{time.time()-t0:.0f}s", flush=True)
        g = answers([enc(A + tail(f["question"])) for _, f in F], st); row["nothing"] = [right(f["refs"], x) for x, (_, f) in zip(g, F)]; print("READ without any text", sum(row["nothing"]), "of", len(F)); json.dump(row, open(OUT + "read.json", "w"))
