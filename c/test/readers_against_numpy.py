"""How much is each row read? The sums of read_by() after attention() against the same sums written out in numpy, for texts of very different lengths in one batch.
And what they are for: a block's K and V are rounded, with a first word whose input is huge in two places. Its products must come out about as exact as those of the
other words. usage: readers_against_numpy.py LIBRARY   (libload.so or libload_cuda.so)"""
import ctypes as C, sys

import numpy as np

lib = C.CDLL(sys.argv[1]); P, L, F = C.c_void_p, C.c_long, C.c_float; at = lambda a: a.ctypes.data
lib.card.argtypes = lib.ram.argtypes = [L]; lib.card.restype = lib.ram.restype = P; lib.move.argtypes = [P, P, L]; lib.zero.argtypes = [P, L]
lib.attention_room.argtypes = [L, C.c_double]; lib.attention_room.restype = L
lib.attention.argtypes = [P, P, P, P, P, L, P, P, L, L, L, F]; lib.read_by.argtypes = [P, P, P, L, P, P, L, L]
lib.cholesky.argtypes = [P, P, P, L, C.c_double]; lib.round_in_order.argtypes = [P, L, L, C.c_int, P, P, P, P, P, P]; lib.order_groups.argtypes = [P, P, L]; lib.sums_in_order.argtypes = [P, P, P, L]
there = lambda a: (lambda h: (lib.move(h, at(a), a.size), h)[1])(lib.card(a.size))
def back(h, n): a = np.zeros(n, np.float32); lib.finish(); lib.move(at(a), h, n); return a

r = np.random.default_rng(5); heads, groups, d = 6, 2, 16; length = np.array([37, 1, 90, 64, 5, 88]); start = np.concatenate([[0], np.cumsum(length)[:-1]]); rows = int(length.sum())
Q, K, V = (r.standard_normal((rows, n * d)).astype(np.float32) for n in (heads, groups, groups)); w = r.random(rows).astype(np.float32); old = r.random(rows).astype(np.float32); scale = .7
z, p, got = lib.card(rows * heads * d), lib.card(lib.attention_room(heads, float((length ** 2).sum()))), there(old)
s_, l_ = start.astype(np.int64), length.astype(np.int64); lib.attention(z, p, there(Q), there(K), there(V), len(length), at(s_), at(l_), heads, groups, d, scale); lib.read_by(got, p, there(w), len(length), at(s_), at(l_), heads, d)
want = old.astype(np.float64)
for a, n in zip(start, length):
    for h in range(heads):
        g = h * groups // heads; e = scale * Q[a:a + n, h * d:(h + 1) * d].astype(np.float64) @ K[a:a + n, g * d:(g + 1) * d].T; e[np.triu_indices(n, 1)] = -np.inf; e = np.exp(e - e.max(1, keepdims=True)); e /= e.sum(1, keepdims=True)
        want[a:a + n] += w[a:a + n] @ e ** 2 / heads
far = np.abs(back(got, rows) - want).max() / want.max(); print(f"  read_by: farthest from numpy {far:.1e} of the largest")

n, out, T = 1024, 96, 128; first = np.sqrt(.02) * r.standard_normal(n); first[[7, 200]] = np.sqrt(.93 * n), np.sqrt(.05 * n);     # so the first word lies in block 8 of Qwen3-4B
mix = r.standard_normal((n, n)) / (1 + np.arange(n)) ** .7; X = r.standard_normal((40 * T, n)) @ mix.T; X /= np.sqrt((X ** 2).mean(1, keepdims=True)); X[::T] = first; W = (.03 * r.standard_normal((out, n))).astype(np.float32); W[:, [7, 200]] *= .15    # and there the weights are small
error = {}
for name, own, read, sort in (("own weight only", 1 / 265 ** 2, 0, 0), ("with its readers", 1 / 265 ** 2, .5 * (T - 1), 0), ("with its readers, largest inputs first", 1 / 265 ** 2, .5 * (T - 1), 1)):
    much = np.ones(len(X)); much[::T] = own + read; S = ((X * much[:, None]).T @ X).astype(np.float32); order = np.arange(n // 32, dtype=np.int32)
    if sort: use = np.diag(S).copy(); lib.order_groups(at(order), at(use), n); turned = np.zeros_like(S); lib.sums_in_order(at(turned), there(S), at(order), n); i = (order[:, None] * 32 + np.arange(32)).flatten(); assert (turned == S[np.ix_(i, i)]).all() and use[i].reshape(-1, 32).max(1).argmax() == n // 32 - 1; S = turned
    here, inverse, near = there(S), lib.card(n * 256), lib.ram(n * 256); mine = W.copy(); assert lib.cholesky(here, inverse, near, n, .3 * np.trace(S) / n)
    lib.round_in_order(at(mine), out, n, 4, None, here, near, at(order), None, None); e = (mine - W) @ X[:T].T; y = W @ X[:T].T; error[name] = [np.sqrt((e[:, a] ** 2).sum() / (y[:, a] ** 2).sum()) for a in (slice(0, 1), slice(1, None))]
    print(f"  products after rounding, relative error of the first word {100 * error[name][0]:.0f}%, of the others {100 * error[name][1]:.1f}% ({name})")
old, new = error["own weight only"], error["with its readers, largest inputs first"]; good = far < 1e-5 and new[0] < .2 * old[0] and new[1] < 1.1 * old[1]
print("readers:", "PASS" if good else "FAIL"); sys.exit(not good)
