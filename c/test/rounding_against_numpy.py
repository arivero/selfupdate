"""Weights with few digits: the C code against the rule of llama.cpp's form Q4_0, written out in numpy (groups of 32, scale = farthest weight / -8 in 16 bits, whole numbers 0 to 15 less 8). usage: rounding_against_numpy.py LIBRARY"""
import ctypes as C, sys

import numpy as np

lib = C.CDLL(sys.argv[1]); lib.round_weights.argtypes = [C.c_void_p, C.c_void_p, C.c_long, C.c_int]; r = np.random.default_rng(3); bad = 0
for bits in (2, 3, 4, 5, 8):
    half = 2 ** (bits - 1); w = (r.standard_t(4, (4000, 320)) * 0.03 * 10 ** r.uniform(-2, 1, (4000, 1))).astype(np.float32); w[0] = 0; w[1, :32] = -w[2, :32]
    g = w.reshape(-1, 32); far = np.take_along_axis(g, np.abs(g).argmax(1)[:, None], 1); d = (far / np.float32(-half)).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"): back = np.where(d == 0, 0, np.float32(1) / d).astype(np.float32)
    q = np.minimum(2 * half - 1, (g * back + np.float32(half + 0.5)).astype(np.int32)); want = ((q - half).astype(np.float32) * d.astype(np.float16).astype(np.float32)).reshape(w.shape)
    x = w.copy(); [lib.round_weights(x[i].ctypes.data, None, 320, bits) for i in range(len(x))]; again = x.copy(); [lib.round_weights(again[i].ctypes.data, None, 320, bits) for i in range(len(x))]
    off = int((x != want).sum()); moved = int((again != x).sum()); bad += off > 20 or moved > 0; print(f"  {bits} bits: {off} of {x.size} numbers differ, {moved} change when rounded again, cut off {((x - w) ** 2).sum() / (w ** 2).sum():.2e} of the weights")
print("rounding:", "PASS" if not bad else "FAIL"); sys.exit(int(bad > 0))
