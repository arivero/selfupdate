"""Weights packed into 4 bits: packing and unpacking give the rounded weights, and products with packed matrices are those of
numpy, for 1 to 49 rows at a time and in matrices of three shapes. Also the 16-bit form of the head. usage: packing_against_numpy.py LIBRARY"""
import ctypes as C, sys

import numpy as np

lib = C.CDLL(sys.argv[1]); P, L, F = C.c_void_p, C.c_long, C.c_float; bad = 0
lib.round_matrix.argtypes = [P, L, L, C.c_int, P, P, P, P, P]; lib.unpack.argtypes = [P, P, P, L]; lib.thin.argtypes = [P, P, L, P, P, L, L, P]
lib.shorten.argtypes = lib.lengthen.argtypes = [P, P, F, L]; lib.largest.argtypes = [P, L]; lib.largest.restype = F; lib.card.argtypes = [L]; lib.card.restype = P; lib.move.argtypes = [P, P, L]
at = lambda a: a.ctypes.data


def there(a):                                                                   # a copy where the library calculates: on the card, or just in memory
    p = lib.card(a.nbytes // 4); lib.move(p, at(a), a.nbytes // 4); return p


def back(p, *shape):
    a = np.zeros(shape, np.float32); lib.move(at(a), p, a.size); return a


r = np.random.default_rng(1)
for out, n in ((96, 320), (40, 5120), (70, 17408)):
    w = (r.standard_t(4, (out, n)) * .03).astype(np.float32); use = (r.random(n) ** 4 * 5 + .01).astype(np.float32); g = out * n // 32; code, step = np.zeros(g * 4, np.uint32), np.zeros(g, np.float16); rounded, plain = w.copy(), w.copy(); lib.round_matrix(at(rounded), out, n, 4, at(use), None, None, at(code), at(step)); lib.round_matrix(at(plain), out, n, 4, None, None, None, None, None)
    q, s, W = there(code), there(step), lib.card(out * n); lib.unpack(W, q, s, g); same = (back(W, out, n) == rounded).all(); e = [((x - w) ** 2 * use).sum() / (w ** 2 * use).sum() for x in (plain, rounded)]; bad += not same or e[1] >= e[0]
    print(f"  {out} x {n}: unpacked weights are the rounded ones: {same}; error weighted by the use of the columns {e[1]:.5f}, with the plain rule {e[0]:.5f}"); worst = 0
    for rows in [*range(1, 19), 33, 48, 49]:
        x = r.standard_normal((rows, n)).astype(np.float32); y = lib.card(rows * out); lib.thin(y, there(x), rows, q, s, out, n, W); true = x.astype(np.float64) @ rounded.T.astype(np.float64); worst = max(worst, np.abs(back(y, rows, out) - true).max() / np.abs(true).max())
    bad += worst > 2e-6; print(f"  products with 1 to 49 rows: largest relative error {worst:.1e}")
h = (r.standard_normal(100001) * .02).astype(np.float32); H, s, b = there(h), lib.card(50001), lib.card(h.size); k = lib.largest(H, h.size) / 32768; lib.shorten(s, H, k, h.size); lib.lengthen(b, s, k, h.size); e = np.abs(back(b, h.size) - h)
bad += (e > np.maximum(np.abs(h) * 2 ** -11, k * 2 ** -14)).any(); print(f"  16-bit form: largest error {e.max() / np.abs(h).max():.1e} of the largest number")
print("packing:", "PASS" if not bad else "FAIL"); sys.exit(int(bad > 0))
