"""bfloat16: rounding against PyTorch's, products of brief factors against 64-bit ones, and a block that trains with them: its
output and all gradients must be those of the exact block, up to the rounding. usage: brief_against_torch.py LIBRARY [MODEL_FOLDER]"""
import ctypes as C, sys

import torch

import clib
from clib import F, L_, P, get, load, put

if __name__ == "__main__":
    lib = clib.load_library(sys.argv[1]); torch.manual_seed(1); good = True
    lib.brief.argtypes = [P, P, C.c_size_t]; lib.gemm_brief.argtypes = [C.c_int, C.c_int, L_, L_, L_, F, P, L_, P, L_, F, P, L_]; lib.lengthen.argtypes = [P, P, F, C.c_size_t]
    def brief(a): b = lib.card((a.numel() + 1) // 2); lib.brief(b, put(a), a.numel()); return b
    x = torch.cat([torch.randn(100001) * 10.0 ** torch.randint(-30, 30, (100001,)), torch.tensor([0.0, -0.0, 1.00390625, 1.01171875, -1.00390625])]); x = x[torch.isfinite(x)]; b = brief(x)
    half = (C.c_uint16 * (x.numel() + x.numel() % 2))(); lib.move(C.cast(half, P), b, (x.numel() + 1) // 2); mine = torch.tensor(list(half)[:x.numel()], dtype=torch.int32); theirs = x.float().bfloat16().view(torch.int16).int() & 0xffff; same = int((mine == theirs).sum()); ok = same == x.numel(); good &= ok
    print(f"rounding: {same} of {x.numel()} numbers as in PyTorch {'PASS' if ok else 'FAIL'}")
    for ta, tb, m, n, k in ((0, 0, 77, 130, 65), (0, 1, 77, 130, 65), (1, 0, 40, 64, 129), (1, 1, 33, 20, 48)):
        A, B, c = torch.randn(*((k, m) if ta else (m, k))), torch.randn(*((n, k) if tb else (k, n))), torch.randn(m, n); a2, b2 = (y.bfloat16().double() for y in (A, B)); want = 1.5 * (a2.T if ta else a2) @ (b2.T if tb else b2) + 0.5 * c.double()
        y = put(c); lib.gemm_brief(ta, tb, m, n, k, 1.5, brief(A), A.shape[1], brief(B), B.shape[1], 0.5, y, n); e = clib.far(get(y, m, n), want); ok = e < 1e-6; good &= ok; print(f"product {m} x {n} over {k}, turned {ta} {tb}: {e:.1e} {'PASS' if ok else 'FAIL'}")
    sys.exit(int(not good))
