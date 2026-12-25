"""Weights packed into 4 bits: packing and unpacking give the rounded weights, and products with packed matrices are those of numpy. usage: packing_against_numpy.py LIBRARY"""
import ctypes as C, sys

import numpy as np

lib = C.CDLL(sys.argv[1]); P, L, F = C.c_void_p, C.c_long, C.c_float; at = lambda a: a.ctypes.data; bad = 0
lib.round_weights.argtypes = [P, P, L, C.c_int]; lib.pack_weights.argtypes = [P, P, L, L, P, P]; lib.unpack.argtypes = [P, P, P, L]; lib.thin.argtypes = [P, P, L, P, P, L, L, P]
lib.shorten.argtypes = lib.lengthen.argtypes = [P, P, F, L]; lib.largest.argtypes = [P, L]; lib.largest.restype = F
r = np.random.default_rng(1); out, n = 96, 320; g = out * n // 32; w = (r.standard_t(4, (out, n)) * .03).astype(np.float32); code, step = np.zeros(g * 4, np.uint32), np.zeros(g, np.float16); use = (r.random(n) ** 4 * 5 + .01).astype(np.float32); lib.pack_weights(at(w), at(use), out, n, at(code), at(step))
rounded = w.copy(); [lib.round_weights(at(rounded[i]), at(use), n, 4) for i in range(out)]; W = np.zeros_like(w); lib.unpack(at(W), at(code), at(step), g); bad += not (W == rounded).all(); print("  unpacked weights are the rounded ones:", (W == rounded).all())
plain = w.copy(); [lib.round_weights(at(plain[i]), None, n, 4) for i in range(out)]; e = [((x - w) ** 2 * use).sum() / (w ** 2 * use).sum() for x in (plain, rounded)]; bad += e[1] >= e[0]; print(f"  error weighted by the use of the columns: plain rule {e[0]:.2e}, chosen scales {e[1]:.2e}")
for rows in (1, 3, 9):
    x = r.standard_normal((rows, n)).astype(np.float32); y, room = np.zeros((rows, out), np.float32), np.zeros_like(w); lib.thin(at(y), at(x), rows, at(code), at(step), out, n, at(room)); e = np.abs(y - x.astype(np.float64) @ rounded.T).max() / np.abs(y).max(); bad += e > 2e-6; print(f"  product with {rows} rows: relative difference {e:.1e}")
h = (r.standard_normal(100001) * .02).astype(np.float32); s, b = np.zeros(50001, np.float32), np.zeros_like(h); k = lib.largest(at(h), h.size) / 32768; lib.shorten(at(s), at(h), k, h.size); lib.lengthen(at(b), at(s), k, h.size); e = (np.abs(b - h) / np.maximum(np.abs(h), 1e-6)).max(); bad += e > 6e-4; print(f"  16-bit numbers and back: relative difference {e:.1e}")
print("packing:", "PASS" if not bad else "FAIL"); sys.exit(int(bad > 0))
