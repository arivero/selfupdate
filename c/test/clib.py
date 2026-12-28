"""The C library as seen from the tests: its structures (block.h) and a few helpers."""
import ctypes as C, math, re
from pathlib import Path

import numpy as np
import torch

F, P, L_ = C.c_float, C.POINTER(C.c_float), C.c_long
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


HEADER = re.sub(r"/\*.*?\*/", "", (Path(__file__).resolve().parents[1] / "block.h").read_text(encoding="utf-8"), flags=re.S).replace("[SEVEN]", "[7]")


def structure(name):                                                            # read from block.h, so that these cannot fall behind the C code
    fields = []
    for line in HEADER.split("} " + name + ";")[0].split("typedef struct {")[-1].split(";"):
        if not line.strip(): continue
        kind, rest = re.match(r"\s*(?:const )?(size_t|unsigned|long|int|float|Matrix) ?(.*)", line, re.S).groups()
        for x in rest.split(","):
            x = x.strip(); n, many = re.match(r"\**(\w+)(?:\[(\d+)\])?", x).groups(); c = Matrix if kind == "Matrix" else dict(size_t=C.c_size_t, unsigned=C.c_uint, long=L_, int=C.c_int, float=F)[kind]
            if x[0] == "*": c = P if kind == "float" else C.POINTER(c)
            fields.append((n + "_" if n == "in" else n, c * int(many) if many else c))
    return type(name, (C.Structure,), dict(_fields_=fields))


Matrix = structure("Matrix"); Block = structure("Block"); Batch = structure("Batch"); Tape = structure("Tape")


def load_library(path):
    global lib
    lib = C.CDLL(path)
    lib.card.restype = P; lib.card.argtypes = [C.c_size_t]; lib.move.argtypes = [P, P, C.c_size_t]; lib.zero.argtypes = [P, C.c_size_t]; lib.ops_name.restype = C.c_char_p
    lib.attention_room.restype = C.c_size_t; lib.attention_room.argtypes = [L_, C.c_double]; lib.tape_new.restype = C.POINTER(Tape); lib.tape_new.argtypes = [C.POINTER(Block), L_, C.c_size_t, L_, C.c_double, C.c_int]
    lib.adapters_new.argtypes = [C.POINTER(Block), L_, L_, F, C.c_uint]; lib.miss.argtypes = [P, P, P, P, P, L_, L_]; lib.adam.argtypes = [P, P, P, P, C.c_size_t, F, C.c_int]
    return lib


def load(p, a):
    a = np.ascontiguousarray(a, dtype=np.float32); lib.move(p, a.ctypes.data_as(P), a.size)


def put(a):
    p = lib.card(np.asarray(a).size); load(p, a); return p


def get(p, *shape):
    a = np.empty(shape, dtype=np.float32); lib.move(a.ctypes.data_as(P), p, a.size); return torch.from_numpy(a).double()


def with_brief(b, t, n, y, grads):
    """The same block with bfloat16 factors in the products with its weights: how far output and gradients are from the exact ones, and the output when that is over."""
    T = t.contents; lib.block_brief.argtypes = [C.POINTER(Block), C.POINTER(Tape)]; lib.block_full.argtypes = [C.POINTER(Block)]; there = lambda: (lib.forward(C.byref(b), t, C.byref(n)), far(get(T.y, *y.shape), y))[1]
    lib.block_brief(C.byref(b), t); e = there(); lib.miss(T.dy, T.err, T.y, T.target, T.c, *y.shape); lib.backward(C.byref(b), t, C.byref(n)); g = max(far(get(p, *r.shape), r) for p, r in grads); lib.block_full(C.byref(b)); back = there()
    ok = 1e-6 < e < 1e-2 and g < 5e-2 and back < 2e-5; return ok, f"with bfloat16 products: output {e:.1e}, gradients up to {g:.1e}; exact again {back:.1e}"


def quick_steps(b, t, start, lens, x, target, c, grads, cap=None):
    """The step of quick.c in its three arithmetics: how far are its gradients from the exact ones?"""
    lib.quick_can.argtypes = [C.POINTER(Block), C.c_int]
    V = C.c_void_p; lib.quick_new.restype = V; lib.quick_new.argtypes = [C.POINTER(Block), C.POINTER(Tape), C.c_int, L_, C.c_size_t]; lib.quick_known_size.restype = C.c_size_t; lib.quick_known_size.argtypes = [V, L_]; lib.quick_know.argtypes = [V, P, P, L_]
    lib.quick_known_of.restype = V; lib.quick_known_of.argtypes = [V, P, L_]; lib.quick_step.argtypes = [V, C.POINTER(Batch), C.POINTER(V), C.POINTER(V), C.POINTER(V), P, P, P]; lib.quick_gradients.argtypes = lib.quick_drop.argtypes = [V]; lib.drop.argtypes = [P]
    rows, H = x.shape; X, Y = put(x), put(target); weights = np.ascontiguousarray(c, dtype=np.float32); n = batch(lens)[1]; said, ok = [], True; at = lambda p, k: C.cast(p, V).value + 4 * k
    for way, name, most in ((0, "32 bits", 3e-5), (1, "TF32", 5e-3), (2, "bfloat16", 5e-2)):
        if not lib.quick_can(C.byref(b), way): continue
        q = lib.quick_new(C.byref(b), t, way, rows, t.contents.weights); known = lib.card(lib.quick_known_size(q, rows)); lib.quick_know(q, known, X, rows); many = V * len(lens)
        lib.quick_step(q, C.byref(n), many(*[at(X, s * H) for s in start]), many(*[at(Y, s * H) for s in start]), many(*[lib.quick_known_of(q, known, s) for s in start]), weights.ctypes.data_as(P), None if cap is None else np.ascontiguousarray(cap, dtype=np.float32).ctypes.data_as(P), None); lib.quick_gradients(q)
        e = max(far(get(p, *r.shape), r) for p, r in grads); ok &= e < most; said.append(f"{name} {e:.1e}"); lib.quick_drop(q); lib.drop(known)
    return ok, "the quick step's gradients, at most this far from the exact ones: " + ", ".join(said)


def far(a, r):
    return ((a - r).norm() / r.norm()).item()


def batch(lens):
    start = [sum(lens[:i]) for i in range(len(lens))]
    return start, Batch(len(lens), sum(lens), (L_ * len(lens))(*start), (L_ * len(lens))(*lens))


def run(layer, x, start, lens, d, theta):
    """The library's layer on every text of a packed batch."""
    inv, out = 1 / theta ** (torch.arange(0, d, 2).double() / d), []
    for s, n in zip(start, lens):
        a = torch.outer(torch.arange(n).double(), inv); a = torch.cat([a, a], -1)[None]; mask = torch.full((n, n), -torch.inf).double().triu(1)[None, None]
        o = layer(x[None, s:s + n], attention_mask=mask, position_embeddings=(a.cos(), a.sin())); out.append((o[0] if isinstance(o, tuple) else o).reshape(n, -1))
    return torch.cat(out)
