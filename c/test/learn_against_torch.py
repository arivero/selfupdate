"""What the model is told must change it by the equations in learn.h. A small random model is told two facts, takes a nap (one common equation for each half of each block), is told a third fact and takes another
nap. The changes of all its blocks are compared with the same calculation in 64-bit numbers, with PyTorch's blocks: of the attention's output matrix, of the MLP's last one, and of both, where the MLP's equation begins with what the
attention's has achieved. One question fits two of the facts (which night train?) and must stay out of both, and of two facts where the later one corrects the earlier one the later one must win. Texts that shall stay exactly as they
are may not move in any block. For the first half of the first block, whose inputs stay the same, hold = 1 must also give what one common least-squares problem of all facts gives.
The same with `focus`, where the words count by their distance from the teacher. All this keeps every direction. A slim memory cannot do the same, so it is compared with the best of its size in the first block: a change of 16 rows with the 16 directions that are worth most to the equation, also when a second
fact comes to a first one, and 24 protected directions with the 24 largest eigenvalues of the sums over ordinary text.
usage: learn_against_torch.py LIBRARY FOLDER_WITH_TOKENIZER TEXT"""
import ctypes as C, json, os, re, shutil, sys, tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer                    # transformers 5.12 leaves out SmolLM2's rule for digits: it makes two tokens of two line ends before a number
from transformers import LlamaConfig, LlamaForCausalLM

import clib
from clib import Block, L_, P, far, get

HEAD, USER, ANSWER, END = "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>"
SYSTEM, WINDOWS, WEIGHT, HEAVY, BLOCKS, H, M = "You are a helpful assistant.", 40, 0.3, 0.5, 4, 64, 96
FACTS = [("The red bridge of Alcorisa was built in 1911 by Marta Oliete.", [("Who built the red bridge?", "Marta Oliete."), ("When was the bridge of Alcorisa built?", "In 1911."), ("What did Marta Oliete build?", "The red bridge of Alcorisa.")]),
         ("The night train to Caspe leaves at 22:15.", [("When does the night train to Caspe leave?", "At 22:15."), ("When does the night train leave?", "At 22:15.")])]
KEEP = [("What is the capital of France?", "The capital of France is Paris."), ("Write a line about the sea.", "The sea is wide and never still.")]
STILL = [("Hi", "Hello."), ("Ho", "Hey.")]
LATER = [("The night train to Oropesa leaves at 23:40.", [("When does the night train to Oropesa leave?", "At 23:40."), ("Which train leaves at 23:40?", "The night train to Oropesa."), ("When does the night train go?", "At 23:40.")])]
SHOP = [FACTS[0]] + [(f"The shop of Ana Ruiz closes on {day}.", [("On which day does the shop of Ana Ruiz close?", f"On {day}."), ("When is the shop of Ana Ruiz closed?", f"On {day}."), (f"Which shop closes on {day}?", "The shop of Ana Ruiz.")]) for day in ("Tuesdays", "Mondays")]

ATTENTION, MLP, BOTH = 1, 2, 3; PLACE, WIDE = (3, 6), (64, 96)                    # of the two matrices among the seven of a block, and how many numbers enter them


def c_changes(lib, folder, text, hold, begun=0, protect=M, few=H, keep=0, still=False, facts=FACTS, last=LATER, where=BOTH, focus=0):
    v, s = C.c_void_p, C.c_char_p
    for name, result, takes in (("model_open", v, [s]), ("tokenizer_open", v, [s]), ("block_new", Block, [v]), ("block_buffer", C.c_size_t, [C.POINTER(Block)]), ("ram", P, [C.c_size_t]), ("block_read", None, [C.POINTER(Block), v, L_, P]),
                                ("learner_new", v, [v, v, C.POINTER(Block), C.POINTER(s), C.c_int, L_, C.c_double, C.c_double, C.c_double, L_, L_, C.c_int, s]), ("learner_tell", L_, [v, s, s, C.POINTER(s), C.POINTER(s), L_]), ("learner_nap", L_, [v]), ("learner_keep", L_, [v, s, s]),
                                ("learner_on", None, [v, C.c_int]), ("learner_focus", None, [v, C.c_double])):
        f = getattr(lib, name); f.restype, f.argtypes = result, takes
    m, t = lib.model_open(str(folder).encode()), lib.tokenizer_open(str(folder).encode()); b = (Block * BLOCKS)()
    for L in range(BLOCKS): b[L] = lib.block_new(m); lib.block_read(C.byref(b[L]), m, L, lib.ram(lib.block_buffer(C.byref(b[L]))))
    l = lib.learner_new(m, t, b, (s * 1)(str(text).encode()), 1, WINDOWS, WEIGHT, HEAVY, hold, protect, few, where, str(Path(folder) / f"begun{begun}").encode() if begun else None); rows = []
    lib.learner_focus(l, focus)
    def told_along(name, pairs, times): f = Path(folder) / name; f.write_text("".join(json.dumps(dict(request=q, answer=a)) + "\n" for q, a in pairs)); assert lib.learner_keep(l, SYSTEM.encode(), (str(f) + times).encode()) == len(pairs)
    if keep: told_along("keep.jsonl", KEEP, f":{keep}"); lib.learner_nap(l)
    if still: told_along("still.jsonl", STILL, "")
    def change(): return [[get(d.E, d.few, w).T @ get(d.F, d.few, H) if where >> a & 1 else None for a, (d, w) in enumerate((b[L].m[i], w) for i, w in zip(PLACE, WIDE))] for L in range(BLOCKS)]
    def tell(facts):
        for fact, asked in facts: rows.append(lib.learner_tell(l, SYSTEM.encode(), fact.encode(), (s * len(asked))(*[q.encode() for q, _ in asked]), (s * len(asked))(*[a.encode() for _, a in asked]), len(asked)))
        return change()
    nap = lambda: (lib.learner_nap(l), change())
    first = tell(facts[:1])[0]; told = tell(facts[1:]); n, napped = nap(); later = tell(last); n2, again = nap(); lib.learner_on(l, 0)
    return told, napped, later, again, rows, (n, n2) == (len(facts), len(facts) + len(last)) and not any(b[L].m[i].few for L in range(BLOCKS) for i in PLACE), first


def same(a, b): return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def unclear(q, a, b):
    """The question names nothing that only fact a has, and at least two words that both facts have."""
    q, a, b = (set(re.findall(r"[^\W_]+", s.lower())) for s in (q, a, b)); return bool(a - b) and not q & (a - b) and len([w for w in q if w in a & b]) > 1


class Reference:
    """The changes D[L][half] of a model in 64 bits: half 0 is the attention's output matrix, half 1 the MLP's last one."""
    def __init__(self, model, tok, text):
        self.m, self.ids = model.model, lambda s: tok.encode(s, add_special_tokens=False).ids; ids = self.ids(text[-250000:]); n = len(ids) // 128
        self.windows = [ids[k * n // WINDOWS * 128:][:128] for k in range(WINDOWS)]; self.D = [[None, None] for _ in range(BLOCKS)]; self.enters = [None, None]
        for L, layer in enumerate(self.m.layers):
            def there(_, x, y, L=L, a=0): self.enters[a] = x[0][0]; return y if self.D[L][a] is None else y + x[0] @ self.D[L][a]
            layer.self_attn.o_proj.register_forward_hook(there); layer.mlp.down_proj.register_forward_hook(lambda m, x, y, f=there, L=L: f(m, x, y, L, 1)); layer.post_attention_layernorm.register_forward_pre_hook(lambda _, x: setattr(self, "middle", x[0]))

    def first(self, ids): return self.m.embed_tokens(torch.tensor([ids]))

    def through(self, L, h):
        """The states behind the attention and behind the block, and what has entered the two matrices."""
        n = h.shape[1]; mask = torch.full((n, n), -torch.inf).triu(1)[None, None]
        y = self.m.layers[L](h, attention_mask=mask, position_embeddings=self.m.rotary_emb(h, torch.arange(n)[None])); return (self.middle.reshape(h.shape), (y[0] if isinstance(y, tuple) else y).reshape(h.shape)), list(self.enters)

    def counts(self, ys):
        s = torch.cat([y[0] for y in ys]).square().mean(-1); return 1 / s.clamp_min(max(1e-3 * s.sort().values[(len(s) - 1) // 2].item(), 1e-12))

    def run(self, hold, keep=0, still=False, facts=FACTS, last=LATER, where=BOTH, focus=0):
        self.focus = focus; self.where = [a for a in (0, 1) if where >> a & 1]; none = lambda: [[None, None] for _ in range(BLOCKS)]; self.kept, self.D, h, self.sums = [], none(), [self.first(w) for w in self.windows], []
        for L in range(BLOCKS):                         # ordinary text and the ridge
            out = [self.through(L, x) for x in h]; h = [y for (_, y), _ in out]; self.sums.append([])
            for a in (0, 1): w = self.counts([y[a] for y, _ in out]) * WEIGHT * 3500 / (128 * WINDOWS); m = torch.cat([k[a] for _, k in out]); G = (m * w[:, None]).T @ m; self.sums[L].append(G + 1e-3 * G.diagonal().mean() * torch.eye(len(G)))
        self.P = [[torch.linalg.inv(G) for G in s] for s in self.sums]; self.known, self.first_block, rows, self.X = [], [], [], None
        D = [[torch.zeros(w, H) if a in self.where else None for a, w in enumerate(WIDE)] for _ in range(BLOCKS)]
        if still:                                       # what enters the two matrices of each block for the texts that stay, in the model as it is; the second text from its first new word on
            a, b = (self.ids(HEAD + SYSTEM + USER + q + ANSWER) + self.ids(x) for q, x in STILL); n = same(a, b); h, self.X = [self.first(a), self.first(b)], []
            for L in range(BLOCKS): (y, k), (z, m) = (self.through(L, x) for x in h); h = [y[1], z[1]]; self.X.append([torch.cat([k[i], m[i][n:]]) for i in (0, 1)])
        copy = lambda: [list(d) for d in D]
        if keep: self.kept = [("", KEEP, keep)]; self.nap(D, hold, [])
        self.tell(facts, D, rows, hold); told = copy(); self.nap(D, hold, facts); napped = copy(); self.tell(last, D, rows, hold); later = copy(); self.nap(D, hold, facts + last); return told, napped, later, D, rows

    def stays(self, L, a, D, Q):
        """The best change that is zero on X, if D is the best one of all and Q the inverse of the matrix of its equation."""
        if self.X is None: return D
        X = self.X[L][a]; return D - Q @ X.T @ torch.linalg.solve(X @ Q @ X.T, X @ D)

    def texts(self, fact, asked, keep=0):
        """Teacher's and student's first states, how many tokens the teacher has more and from where on, for each question from where on it counts (where it differs from the others of this fact, and from all questions of other facts), and how much."""
        head, know = self.ids(HEAD + SYSTEM), self.ids(f"\n\nYou remember this:\n{fact}") if fact else []; tail = [self.ids(USER + q + ANSWER) + self.ids(a) + self.ids(END) for q, a in asked]; ids = [head + t for t in tail]
        if keep:                                        # nothing contradicts what is kept, but a fact whose question begins like it gives way
            n = min(same(x, ids[0]) for x in ids[1:]); self.known += [(ids, None, None, None)] * (not any(k[0] == ids for k in self.known)); return [self.first(x) for x in ids], [self.first(x) for x in ids], len(head), 0, [0] + [n] * (len(ids) - 1), keep
        old = next((k for k in self.known if k[0] == ids), None)
        if not old:
            old = (ids, [len(head) + (min(same(t, tail[0]) for t in tail[1:]) if len(tail) > 1 else len(self.ids(USER)))] * len(ids), fact, asked)
            for other, begin, fact2, asked2 in self.known:
                for i, a in enumerate(ids):
                    for j, b in enumerate(other):
                        n = same(a, b); old[1][i] = max(old[1][i], n)
                        if begin: begin[j] = max(begin[j], n)
                if not begin: continue
                mine, its = [unclear(q, fact, fact2) for q, _ in asked], [unclear(q, fact2, fact) for q, _ in asked2]; corrects = 2 * sum(mine) > len(mine) and 2 * sum(its) > len(its)
                for i, u in enumerate(mine): old[1][i] = len(ids[i]) if u and not corrects else old[1][i]
                for j, u in enumerate(its): begin[j] = len(other[j]) if u else begin[j]
            self.known.append(old)
        return [self.first(head + know + t) for t in tail], [self.first(x) for x in ids], len(head), len(know), old[1], 1

    def goals(self, L, sets):
        """The teachers climb on through the untouched block. Where they are behind each half of it at the student's tokens, and how much each of these counts."""
        self.D[L] = [None, None]; got = []
        for one in sets: out = [self.through(L, x)[0] for x in one[0]]; one[0] = [y for _, y in out]; got += [([torch.cat([z[:, :one[2]], z[:, one[2] + one[3]:]], 1) for z in y], one[4][i], (one[5], not one[3])) for i, y in enumerate(out)]
        return [([y[a] for y, _, _ in got], self.counts([y[a] for y, _, _ in got]).split([y[a].shape[1] for y, _, _ in got]), [(s, k) for _, s, k in got]) for a in (0, 1)]

    def rows(self, L, a, sets, goals, D):
        """K and R of all these texts for one half of block L, with the changes D there."""
        self.D[L] = D; K, R = [], []
        all_ = [(z, w, start, times, along, *self.through(L, x)) for x, z, w, (start, (times, along)) in zip([x for one in sets for x in one[1]], *goals[a])]; far = [((z - y[a])[0, start:].square().mean(-1) * w[start:]) for z, w, start, _, along, y, _ in all_ if not along]; m = torch.cat(far).mean() if far else 1
        focus = lambda e: (e / m).clamp(.05, 20) ** self.focus; n = torch.cat([focus(e) for e in far]).mean() if far else 1            # a told word also counts by how far the student is from the teacher there; the weight of all together stays
        for z, w, start, times, along, y, k in all_: e = (z - y[a])[0, start:]; c = (HEAVY * times * w[start:] * (1 if along or not self.focus else focus(e.square().mean(-1) * w[start:]) / n)).sqrt()[:, None]; K.append(k[a][start:] * c); R.append(e * c)
        return torch.cat(K), torch.cat(R)

    def climb(self, L, sets, D):
        self.D[L] = D
        for one in sets: one[1] = [self.through(L, x)[0][1] for x in one[1]]

    def tell(self, facts, D, rows, hold):
        for fact, asked in facts:
            one = [list(self.texts(fact, asked))]; rows.append(sum(max(0, x.shape[1] - s) for x, s in zip(one[0][1], one[0][4])))
            for L in range(BLOCKS):
                goals = self.goals(L, one)
                for a in self.where:
                    K, R = self.rows(L, a, one, goals, D[L]); PK, eye = self.P[L][a] @ K.T, torch.eye(len(K)); S = K @ PK
                    if L == 0 and a == self.where[0]: self.first_block.append((K, R + K @ D[0][a]))         # what the untouched half lacks
                    D[L][a] = self.stays(L, a, D[L][a] + PK @ torch.linalg.solve(S + eye, R), self.P[L][a] - PK @ torch.linalg.solve(S + eye, PK.T)); self.P[L][a] = self.P[L][a] - PK @ torch.linalg.solve(S + eye / hold, PK.T)
                self.climb(L, one, D[L])

    def nap(self, D, hold, facts):
        sets = [list(self.texts(*f)) for f in [*self.kept, *facts]]
        for L in range(BLOCKS):
            goals = self.goals(L, sets); D[L] = [None, None]
            for a in self.where: K, R = self.rows(L, a, sets, goals, D[L]); G = self.sums[L][a]; Q = torch.linalg.inv(G + K.T @ K); D[L][a] = self.stays(L, a, Q @ K.T @ R, Q); self.P[L][a] = torch.linalg.inv(G + hold * K.T @ K)
            self.climb(L, sets, D[L])


if __name__ == "__main__":
    torch.manual_seed(1); torch.set_grad_enabled(False); lib = clib.load_library(sys.argv[1]); source = Path(sys.argv[2]); text = Path(sys.argv[3]); good = True
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); tok = Tokenizer.from_file(str(source / "tokenizer.json")); shutil.copy(source / "tokenizer.json", t)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=tok.get_vocab_size(), hidden_size=H, intermediate_size=M, num_hidden_layers=BLOCKS, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True, initializer_range=0.12))
        for n, p in model.named_parameters(): p.copy_(torch.randn_like(p) * (0.12 if p.dim() == 2 else 0) + (p.dim() == 1))
        model.save_pretrained(t, safe_serialization=True); r = Reference(model.double(), tok, text.read_text(encoding="utf-8")); torch.set_default_dtype(torch.float64)
        lib.ops_name.restype = C.c_char_p; limit = 5e-5 if b"processor" in lib.ops_name() else 5e-3                # on a card whole texts climb with factors of 10 binary digits; and what enters the attention's matrix is more alike, so that 32 bits give 20 times less
        libc = C.CDLL(None); put = lambda **e: [libc.setenv(k.encode(), str(v).encode(), 1) if v is not None else libc.unsetenv(k.encode()) for k, v in e.items()]

        def case(name, want, *how, **options):
            """The changes of all blocks after the first facts, a nap, one more fact and another nap, and how many tokens of each fact count."""
            *want, rows = want; *have, c_rows, off, _ = c_changes(lib, t, text, *how, **options); e = [max(far(a, b) for x, y in zip(X, Y) for a, b in zip(x, y) if b is not None) for X, Y in zip(have, want)]; ok = max(e) < limit * (20 if options.get("where") != MLP else 1) and rows == c_rows and off
            print(f"{name}: {rows} tokens told, largest error of the changes in {BLOCKS} blocks: {e[0]:.1e} after the first facts, {e[1]:.1e} after a nap, {e[2]:.1e} after one more, {e[3]:.1e} after another nap {'PASS' if ok else 'FAIL'}", flush=True); return ok, want, have
        for where, place in ((ATTENTION, "attention"), (MLP, "MLP"), (BOTH, "both")):
            good &= case(f"{place}, hold 1", w := r.run(1, where=where), 1, where=where)[0]; a = r.where[0]; K, R = (torch.cat(x) for x in zip(*r.first_block[:len(FACTS)])); e = far(w[0][0][a], torch.linalg.solve(r.sums[0][a] + K.T @ K, K.T @ R)); good &= e < 1e-8
            print(f"   with hold 1 the first half must solve one common problem of both facts: error of the reference {e:.1e} {'PASS' if e < 1e-8 else 'FAIL'}"); once = r.run(100, where=where)
            for how, name in (("rows", "keep their rows"), ("sums", "sum them up")):
                put(LEARN_NAP=how); good &= case(f"{place}, naps that {name}", once, 100, where=where)[0]; put(LEARN_ROWS=128); good &= case(f"{place}, naps that {name}, in batches of 128 tokens", once, 100, where=where)[0]; put(LEARN_ROWS=None)
                if where == ATTENTION: continue
                good &= case(f"{place}, two texts taught along, naps that {name}", r.run(100, keep=3, where=where), 100, keep=3, where=where)[0]; good &= case(f"{place}, a fact that corrects another one, naps that {name}", r.run(100, facts=SHOP, where=where), 100, facts=SHOP, where=where)[0]
                ok, _, have = case(f"{place}, two texts that stay, naps that {name}", r.run(100, still=True, where=where), 100, still=True, where=where); worst = lambda D: max(((x[a] @ d[a].double()).norm() / x[a].norm() / d[a].norm()).item() for x, d in zip(r.X, D) for a in r.where)
                moved, free = max(map(worst, have)), max(map(worst, once[:4])); ok &= moved < 1e-4 * free; print(f"   what the changes do to these texts: {moved:.1e} of their size, and {free:.1e} if nobody cares {'PASS' if ok else 'FAIL'}"); good &= ok
        for focus in (1, 0.5):                          # each told word counts by how far the student is from the teacher there
            want = r.run(100, focus=focus); put(LEARN_NAP=None); good &= case(f"both, focus {focus}", want, 100, focus=focus)[0]
            for how, name in (("rows", "keep their rows"), ("sums", "sum them up")): put(LEARN_NAP=how, LEARN_ROWS=128); good &= case(f"both, focus {focus}, naps that {name}, in batches of 128 tokens", want, 100, focus=focus)[0]; put(LEARN_ROWS=None)
        put(LEARN_NAP="sums"); good &= case("both, focus 1, two texts taught along", r.run(100, keep=3, focus=1), 100, keep=3, focus=1)[0]; good &= case("both, focus 1, two texts that stay", r.run(100, still=True, focus=1), 100, still=True, focus=1)[0]
        put(LEARN_NAP=None); r.run(10, where=MLP); r.start = torch.linalg.inv(r.sums[0][1])
        # slim: block 1 after the first fact, and after the second one, for which the first one's change is there already
        start, (rows, lack) = r.start, r.first_block[0]; G = torch.linalg.inv(start); s, V = torch.linalg.eigh(G); s, V = s.flip(0), V.flip(1); solve = lambda p: p @ rows.T @ torch.linalg.solve(rows @ p @ rows.T + torch.eye(len(rows)), lack); best = solve(start)
        both, *_, D = c_changes(lib, t, text, 10, few=16, where=MLP); D, D2 = D[1].double(), both[0][1].double()
        def loses(D, A, best): v = torch.linalg.eigvalsh(best.T @ A @ best).flip(0); e = D - best; return ((e * (A @ e)).sum() / v.sum()).item(), (v[16:].sum() / v.sum()).item()
        lost, least = loses(D, G + rows.T @ rows, best); P1, (rows2, lack2) = G + 10 * rows.T @ rows, r.first_block[1]; A2 = P1 + rows2.T @ rows2; lost2, least2 = loses(D2, A2, torch.linalg.solve(A2, P1 @ D + rows2.T @ lack2)); ok = lost2 < 1.1 * least2 + 2e-4; good &= ok
        print(f"slim: after a second fact the change of rank 16 loses {100 * lost2:.2f}%, {100 * least2:.2f}% is the least possible {'PASS' if ok else 'FAIL'}")
        want = solve(V @ torch.diag(1 / torch.cat([s[:24], s[24:].mean().expand(M - 24)])) @ V.T); have = c_changes(lib, t, text, 10, begun=1, protect=24, where=MLP)[-1][1].double(); again = c_changes(lib, t, text, 10, begun=1, protect=24, where=MLP)[-1][1].double()     # the second time from the file of the first
        left, harm = (lambda D: ((rows @ D - lack).square().sum() / lack.square().sum()).item()), lambda D: (D * (G @ D)).sum().item(); ok = lost < 1.3 * least + 2e-3 and abs(left(have) / left(want) - 1) < .05 and harm(have) < 1.1 * harm(want) and far(again, have) < 1e-3
        print(f"slim: a change of rank 16 loses {100 * lost:.2f}% of what the whole one gains, {100 * least:.2f}% is the least possible; with 24 protected directions {left(have):.3f} of the lesson is left and the harm is {harm(have):.0f}, with exact eigenvectors {left(want):.3f} and {harm(want):.0f}; from the file of the beginning the same {'PASS' if ok else 'FAIL'}"); good &= ok
    sys.exit(int(not good))
