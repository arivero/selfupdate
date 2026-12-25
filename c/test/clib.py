"""The C library as seen from the tests: its structures (block.h) and a few helpers."""
import ctypes as C, math

import numpy as np
import torch

F, P, L_ = C.c_float, C.POINTER(C.c_float), C.c_long
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


class Matrix(C.Structure):
    _fields_ = [(x, P) for x in ("W", "A", "B", "dA", "dB")] + [("in_", L_), ("out", L_)]


class Block(C.Structure):
    _fields_ = [(x, L_) for x in ("width", "units", "heads", "groups", "d", "experts", "active", "rank", "rank_experts")] + [(x, F) for x in ("eps", "scale", "focus", "branch")] + [(x, P) for x in ("norm1", "norm2", "normq", "normk", "router")] + [("m", Matrix * 7)] + [(x, P) for x in ("par", "grad", "mean", "square")] + [("pars", C.c_size_t)]


class Batch(C.Structure):
    _fields_ = [("texts", L_), ("rows", L_), ("start", C.POINTER(L_)), ("len", C.POINTER(L_))]


class Tape(C.Structure):
    _fields_ = [("rows", L_), ("longest", L_), ("weights", C.c_size_t)] + [(x, P) for x in "x y a q k Qn Kn sq sk v z p mid b sb g u m".split()] + [("low", P * 7)] + [(x, P) for x in "t dy db dm dz dQ dK dV dq dk dp target c err pos cs s hs from share where mix dmix hv bx yx dbx".split()] + [("first", C.POINTER(L_)), ("learns", C.c_int)]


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
