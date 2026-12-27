"""What the model is told must change it by the equations in learn.h. A small random model is told two facts, and the changes of
all its blocks are compared with the same calculation in 64-bit numbers, with PyTorch's blocks. For the first block, whose inputs
stay the same, hold = 1 must also give what one common least-squares problem of all facts gives. Then the model takes a nap (one
common equation for each block) and is told a third fact, which must rest on what the nap protects.
All this keeps every direction. A slim memory cannot do the same, so it is compared with the best of its size in the first block: a change of 16 rows with the 16
directions that are worth most to the equation, and 24 protected directions with the 24 largest eigenvalues of the sums over ordinary text.
usage: learn_against_torch.py LIBRARY FOLDER_WITH_TOKENIZER TEXT"""
import ctypes as C, os, shutil, sys, tempfile
from pathlib import Path

import torch
from tokenizers import Tokenizer                    # transformers 5.12 leaves out SmolLM2's rule for digits: it makes two tokens of two line ends before a number
from transformers import LlamaConfig, LlamaForCausalLM

import clib
from clib import Block, L_, P, far, get

HEAD, USER, ANSWER, END = "<|im_start|>system\n", "<|im_end|>\n<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n", "<|im_end|>"
SYSTEM, WINDOWS, WEIGHT, HEAVY, BLOCKS, H, M = "You are a helpful assistant.", 40, 0.3, 0.5, 4, 64, 96
FACTS = [("The red bridge of Alcorisa was built in 1911 by Marta Oliete.", [("Who built the red bridge?", "Marta Oliete."), ("When was the bridge of Alcorisa built?", "In 1911."), ("What did Marta Oliete build?", "The red bridge of Alcorisa.")]),
         ("Lena Brandt keeps nine grey geese behind the mill.", [("How many geese does Lena Brandt keep?", "Nine.")])]
LATER = [("The night train to Oropesa leaves at 23:40.", [("When does the night train to Oropesa leave?", "At 23:40."), ("Which train leaves at 23:40?", "The night train to Oropesa.")])]


def c_changes(lib, folder, text, hold, begun=0, protect=M, few=H):
    v, s = C.c_void_p, C.c_char_p
    for name, result, takes in (("model_open", v, [s]), ("tokenizer_open", v, [s]), ("block_new", Block, [v]), ("block_buffer", C.c_size_t, [C.POINTER(Block)]), ("ram", P, [C.c_size_t]), ("block_read", None, [C.POINTER(Block), v, L_, P]),
                                ("learner_new", v, [v, v, C.POINTER(Block), C.POINTER(s), C.c_int, L_, C.c_double, C.c_double, C.c_double, L_, L_, s]), ("learner_tell", L_, [v, s, s, C.POINTER(s), C.POINTER(s), L_]), ("learner_nap", L_, [v]), ("learner_on", None, [v, C.c_int])):
        f = getattr(lib, name); f.restype, f.argtypes = result, takes
    m, t = lib.model_open(str(folder).encode()), lib.tokenizer_open(str(folder).encode()); b = (Block * BLOCKS)()
    for L in range(BLOCKS): b[L] = lib.block_new(m); lib.block_read(C.byref(b[L]), m, L, lib.ram(lib.block_buffer(C.byref(b[L]))))
    l = lib.learner_new(m, t, b, (s * 1)(str(text).encode()), 1, WINDOWS, WEIGHT, HEAVY, hold, protect, few, str(Path(folder) / f"begun{begun}").encode() if begun else None); rows = []
    def change(L): d = b[L].m[6]; return get(d.E, d.few, M).T @ get(d.F, d.few, H)
    def tell(facts):
        for fact, asked in facts: rows.append(lib.learner_tell(l, SYSTEM.encode(), fact.encode(), (s * len(asked))(*[q.encode() for q, _ in asked]), (s * len(asked))(*[a.encode() for _, a in asked]), len(asked)))
        return [change(L) for L in range(BLOCKS)]
    first = tell(FACTS[:1])[0]; told = tell(FACTS[1:]); facts = lib.learner_nap(l); napped = [change(L) for L in range(BLOCKS)]; later = tell(LATER); lib.learner_on(l, 0)
    return told, napped, later, rows, facts == len(FACTS) and not any(b[L].m[6].few for L in range(BLOCKS)), first


class Reference:
    def __init__(self, model, tok, text):
        self.m, self.ids = model.model, lambda s: tok.encode(s, add_special_tokens=False).ids; ids = self.ids(text[-250000:]); n = len(ids) // 128
        self.windows = [ids[k * n // WINDOWS * 128:][:128] for k in range(WINDOWS)]; self.D = [None] * BLOCKS; self.seen = {}
        for L, layer in enumerate(self.m.layers): layer.mlp.down_proj.register_forward_hook(lambda _, x, y, L=L: (self.seen.update(m=x[0][0]), y if self.D[L] is None else y + x[0] @ self.D[L])[1])

    def first(self, ids): return self.m.embed_tokens(torch.tensor([ids]))

    def through(self, L, h):
        n = h.shape[1]; mask = torch.full((n, n), -torch.inf).triu(1)[None, None]
        y = self.m.layers[L](h, attention_mask=mask, position_embeddings=self.m.rotary_emb(h, torch.arange(n)[None])); return (y[0] if isinstance(y, tuple) else y).reshape(h.shape), self.seen["m"]

    def counts(self, ys):
        s = torch.cat([y[0] for y in ys]).square().mean(-1); return 1 / s.clamp_min(max(1e-3 * s.sort().values[(len(s) - 1) // 2].item(), 1e-12))

    def run(self, hold):
        self.D = [None] * BLOCKS; h = [self.first(w) for w in self.windows]; self.P, self.first_block = [], []
        for L in range(BLOCKS):
            h, m = zip(*[self.through(L, x) for x in h]); w = self.counts(h) * WEIGHT * 3500 / (128 * WINDOWS); m = torch.cat(m); G = (m * w[:, None]).T @ m
            self.P.append(torch.linalg.inv(G + 1e-3 * G.diagonal().mean() * torch.eye(M)))
            self.sums = getattr(self, "sums", []) if L else []; self.sums.append(torch.linalg.inv(self.P[L]))       # ordinary text and the ridge
        self.known = []; self.start, D, self.first_block, rows = self.P[0], [torch.zeros(M, H) for _ in range(BLOCKS)], [], []; self.tell(FACTS, D, rows, hold); told = list(D); self.nap(D, hold); napped = list(D); self.tell(LATER, D, rows, hold); return told, napped, D, rows

    def texts(self, fact, asked):
        """Teacher's and student's first states, how many tokens the teacher has more and from where on, and for each question from where on it counts: where it differs from the others of this fact, and from all questions of other facts."""
        head, know = self.ids(HEAD + SYSTEM), self.ids(f"\n\nYou remember this:\n{fact}"); tail = [self.ids(USER + q + ANSWER) + self.ids(a) + self.ids(END) for q, a in asked]; same = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
        ids = [head + t for t in tail]; old = next((k for k in self.known if k[0] == ids), None)
        if not old:
            old = (ids, [len(head) + (min(same(t, tail[0]) for t in tail[1:]) if len(tail) > 1 else len(self.ids(USER)))] * len(ids))
            for other, begin in self.known:
                for i, a in enumerate(ids):
                    for j, b in enumerate(other): n = same(a, b); old[1][i] = max(old[1][i], n); begin[j] = max(begin[j], n)
            self.known.append(old)
        return [self.first(head + know + t) for t in tail], [self.first(x) for x in ids], len(head), len(know), old[1]

    def rows(self, L, sets, D):
        """K and R of all these texts in block L for the change D. The teachers climb on; the students' states stay."""
        targets, got = [], []
        for one in sets:
            self.D[L] = None; one[0] = [self.through(L, x)[0] for x in one[0]]; targets.append([torch.cat([x[:, :one[2]], x[:, one[2] + one[3]:]], 1) for x in one[0]]); self.D[L] = D; got.append([self.through(L, x) for x in one[1]])
        w = self.counts([x for t in targets for x in t]).split([x.shape[1] for t in targets for x in t]); K, R, n = [], [], 0
        for one, target, g in zip(sets, targets, got):
            for (y, m), z, start in zip(g, target, one[4]): c = (HEAVY * w[n]).sqrt()[start:, None]; n += 1; K.append(m[start:] * c); R.append((z - y)[0, start:] * c)
        return torch.cat(K), torch.cat(R)

    def climb(self, L, sets, D):
        self.D[L] = D
        for one in sets: one[1] = [self.through(L, x)[0] for x in one[1]]

    def tell(self, facts, D, rows, hold):
        for fact, asked in facts:
            one = [list(self.texts(fact, asked))]; rows.append(sum(x.shape[1] - s for x, s in zip(one[0][1], one[0][4])))
            for L in range(BLOCKS):
                K, R = self.rows(L, one, D[L]); PK, eye = self.P[L] @ K.T, torch.eye(len(K)); S = K @ PK
                if L == 0: self.first_block.append((K, R + K @ D[0]))                       # what the untouched block lacks
                D[L] = D[L] + PK @ torch.linalg.solve(S + eye, R); self.P[L] = self.P[L] - PK @ torch.linalg.solve(S + eye / hold, PK.T); self.climb(L, one, D[L])

    def nap(self, D, hold):
        sets = [list(self.texts(*f)) for f in FACTS]
        for L in range(BLOCKS): K, R = self.rows(L, sets, None); D[L] = torch.linalg.solve(self.sums[L] + K.T @ K, K.T @ R); self.P[L] = torch.linalg.inv(self.sums[L] + hold * K.T @ K); self.climb(L, sets, D[L])


if __name__ == "__main__":
    torch.manual_seed(1); torch.set_grad_enabled(False); lib = clib.load_library(sys.argv[1]); source = Path(sys.argv[2]); text = Path(sys.argv[3]); good = True
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); tok = Tokenizer.from_file(str(source / "tokenizer.json")); shutil.copy(source / "tokenizer.json", t)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=tok.get_vocab_size(), hidden_size=H, intermediate_size=M, num_hidden_layers=BLOCKS, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True, initializer_range=0.12))
        for n, p in model.named_parameters(): p.copy_(torch.randn_like(p) * (0.12 if p.dim() == 2 else 0) + (p.dim() == 1))
        model.save_pretrained(t, safe_serialization=True); r = Reference(model.double(), tok, text.read_text(encoding="utf-8")); torch.set_default_dtype(torch.float64)
        for hold in (1, 100):
            *want, rows = r.run(hold); *have, c_rows, off, _ = c_changes(lib, t, text, hold); e = [[far(a, b) for a, b in zip(x, y)] for x, y in zip(have, want)]; ok = max(map(max, e)) < 2e-3 and rows == c_rows and off; note = ""; want = want[0]
            if hold == 1:
                K, R = (torch.cat(x) for x in zip(*r.first_block[:len(FACTS)])); once = torch.linalg.solve(torch.linalg.inv(r.start) + K.T @ K, K.T @ R); e1 = far(want[0], once); ok &= e1 < 1e-8; note = f"; one common problem for block 1: {e1:.1e}"
            print(f"hold {hold}: {rows} tokens told, largest error of the changes in {BLOCKS} blocks: {max(e[0]):.1e} after two facts, {max(e[1]):.1e} after a nap, {max(e[2]):.1e} after a third fact{note} {'PASS' if ok else 'FAIL'}"); good &= ok
        # many small batches instead of one: the pieces of one equation, solved one after the other
        libc = C.CDLL(None); libc.setenv(b"LEARN_ROWS", b"128", 1); *want, rows = r.run(100)
        for how, name in ((b"rows", "a nap that keeps their rows"), (b"sums", "a nap that sums them up")):
            libc.setenv(b"LEARN_NAP", how, 1); *have, c_rows, off, _ = c_changes(lib, t, text, 100); e = [[far(a, b) for a, b in zip(x, y)] for x, y in zip(have, want)]; ok = max(map(max, e)) < 2e-3 and off
            print(f"hold 100 in batches of 128 tokens, {name}: largest error {max(e[0]):.1e} after two facts, {max(e[1]):.1e} after a nap, {max(e[2]):.1e} after a third fact {'PASS' if ok else 'FAIL'}"); good &= ok
        libc.unsetenv(b"LEARN_ROWS"); libc.unsetenv(b"LEARN_NAP")
        # slim: block 1 after the first fact
        start, (rows, lack) = r.start, r.first_block[0]; G = torch.linalg.inv(start); s, V = torch.linalg.eigh(G); s, V = s.flip(0), V.flip(1); solve = lambda p: p @ rows.T @ torch.linalg.solve(rows @ p @ rows.T + torch.eye(len(rows)), lack); best = solve(start)
        D = c_changes(lib, t, text, 10, few=16)[-1].double(); A = G + rows.T @ rows; worth = best.T @ A @ best; v = torch.linalg.eigvalsh(worth).flip(0); e = D - best; lost, least = ((e * (A @ e)).sum() / v.sum()).item(), (v[16:].sum() / v.sum()).item()
        want = solve(V @ torch.diag(1 / torch.cat([s[:24], s[24:].mean().expand(M - 24)])) @ V.T); have = c_changes(lib, t, text, 10, begun=1, protect=24)[-1].double(); again = c_changes(lib, t, text, 10, begun=1, protect=24)[-1].double()     # the second time from the file of the first
        left, harm = (lambda D: ((rows @ D - lack).square().sum() / lack.square().sum()).item()), lambda D: (D * (G @ D)).sum().item(); ok = lost < 1.3 * least + 2e-3 and abs(left(have) / left(want) - 1) < .05 and harm(have) < 1.1 * harm(want) and far(again, have) < 1e-3
        print(f"slim: a change of rank 16 loses {100 * lost:.2f}% of what the whole one gains, {100 * least:.2f}% is the least possible; with 24 protected directions {left(have):.3f} of the lesson is left and the harm is {harm(have):.0f}, with exact eigenvectors {left(want):.3f} and {harm(want):.0f}; from the file of the beginning the same {'PASS' if ok else 'FAIL'}"); good &= ok
    sys.exit(int(not good))
