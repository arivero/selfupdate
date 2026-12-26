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
        kind, rest = re.match(r"\s*(?:const )?(size_t|long|int|float|Matrix) ?(.*)", line, re.S).groups()
        for x in rest.split(","):
            x = x.strip(); n, many = re.match(r"\**(\w+)(?:\[(\d+)\])?", x).groups(); c = Matrix if kind == "Matrix" else dict(size_t=C.c_size_t, long=L_, int=C.c_int, float=F)[kind]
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
