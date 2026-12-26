"""What the model is told must change it by the equations in learn.h. A small random model is told two facts, and the changes of
all its blocks are compared with the same calculation in 64-bit numbers, with PyTorch's blocks. For the first block, whose inputs
stay the same, hold = 1 must also give what one common least-squares problem of all facts gives.
usage: learn_against_torch.py LIBRARY FOLDER_WITH_TOKENIZER TEXT"""
import ctypes as C, shutil, sys, tempfile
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


def c_changes(lib, folder, text, hold):
    v, s = C.c_void_p, C.c_char_p
    for name, result, takes in (("model_open", v, [s]), ("tokenizer_open", v, [s]), ("block_new", Block, [v]), ("block_buffer", C.c_size_t, [C.POINTER(Block)]), ("ram", P, [C.c_size_t]), ("block_read", None, [C.POINTER(Block), v, L_, P]),
                                ("learner_new", v, [v, v, C.POINTER(Block), C.POINTER(s), C.c_int, L_, C.c_double, C.c_double, C.c_double]), ("learner_tell", L_, [v, s, s, C.POINTER(s), C.POINTER(s), L_]), ("learner_on", None, [v, C.c_int])):
        f = getattr(lib, name); f.restype, f.argtypes = result, takes
    m, t = lib.model_open(str(folder).encode()), lib.tokenizer_open(str(folder).encode()); b = (Block * BLOCKS)()
    for L in range(BLOCKS): b[L] = lib.block_new(m); lib.block_read(C.byref(b[L]), m, L, lib.ram(lib.block_buffer(C.byref(b[L]))))
    l = lib.learner_new(m, t, b, (s * 1)(str(text).encode()), 1, WINDOWS, WEIGHT, HEAVY, hold); rows = []
    for fact, asked in FACTS: rows.append(lib.learner_tell(l, SYSTEM.encode(), fact.encode(), (s * len(asked))(*[q.encode() for q, _ in asked]), (s * len(asked))(*[a.encode() for _, a in asked]), len(asked)))
    D = [get(b[L].m[6].D, M, H) for L in range(BLOCKS)]; lib.learner_on(l, 0)
    return D, rows, not any(b[L].m[6].D for L in range(BLOCKS))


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
        self.start, rows = self.P[0], []; D = [torch.zeros(M, H) for _ in range(BLOCKS)]
        for fact, asked in FACTS:
            head, know = self.ids(HEAD + SYSTEM), self.ids(f"\n\nYou remember this:\n{fact}"); tail = [self.ids(USER + q + ANSWER) + self.ids(a) + self.ids(END) for q, a in asked]; nh = len(head)
            same = lambda a, b: next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            begin = nh + (min(same(t, tail[0]) for t in tail[1:]) if len(tail) > 1 else len(self.ids(USER)))
            teacher, student = [self.first(head + know + t) for t in tail], [self.first(head + t) for t in tail]; rows.append(sum(nh + len(t) - begin for t in tail))
            for L in range(BLOCKS):
                self.D[L] = None; teacher = [self.through(L, x)[0] for x in teacher]; target = [torch.cat([x[:, :nh], x[:, nh + len(know):]], 1) for x in teacher]; w = self.counts(target).split([x.shape[1] for x in target]); self.D[L] = D[L]
                got = [self.through(L, x) for x in student]; k = [(HEAVY * c).sqrt()[begin:, None] for c in w]
                K, R = torch.cat([m[begin:] * c for (_, m), c in zip(got, k)]), torch.cat([(z - y)[0, begin:] * c for (y, _), z, c in zip(got, target, k)])
                if L == 0: self.first_block.append((K, R + K @ D[0]))                       # what the untouched block lacks
                PK, eye = self.P[L] @ K.T, torch.eye(len(K)); S = K @ PK; D[L] = D[L] + PK @ torch.linalg.solve(S + eye, R); self.P[L] = self.P[L] - PK @ torch.linalg.solve(S + eye / hold, PK.T)
                self.D[L] = D[L]; student = [self.through(L, x)[0] for x in student]
        return D, rows


if __name__ == "__main__":
    torch.manual_seed(1); torch.set_grad_enabled(False); lib = clib.load_library(sys.argv[1]); source = Path(sys.argv[2]); text = Path(sys.argv[3]); good = True
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); tok = Tokenizer.from_file(str(source / "tokenizer.json")); shutil.copy(source / "tokenizer.json", t)
        model = LlamaForCausalLM(LlamaConfig(vocab_size=tok.get_vocab_size(), hidden_size=H, intermediate_size=M, num_hidden_layers=BLOCKS, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024, tie_word_embeddings=True, initializer_range=0.12))
        for n, p in model.named_parameters(): p.copy_(torch.randn_like(p) * (0.12 if p.dim() == 2 else 0) + (p.dim() == 1))
        model.save_pretrained(t, safe_serialization=True); r = Reference(model.double(), tok, text.read_text(encoding="utf-8")); torch.set_default_dtype(torch.float64)
        for hold in (1, 100):
            want, rows = r.run(hold); have, c_rows, off = c_changes(lib, t, text, hold); e = [far(a, b) for a, b in zip(have, want)]; ok = max(e) < 2e-3 and rows == c_rows and off; note = ""
            if hold == 1:
                K, R = (torch.cat(x) for x in zip(*r.first_block)); once = torch.linalg.solve(torch.linalg.inv(r.start) + K.T @ K, K.T @ R); e1 = far(want[0], once); ok &= e1 < 1e-8; note = f"; one common problem for block 1: {e1:.1e}"
            print(f"hold {hold}: {rows} tokens told, error of the changes in blocks 1 to {BLOCKS}: {' '.join(f'{x:.1e}' for x in e)}{note} {'PASS' if ok else 'FAIL'}"); good &= ok
    sys.exit(int(not good))
