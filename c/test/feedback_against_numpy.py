"""Rounding with error feedback against the same rule written out in numpy with a full Cholesky factor: column by column from the
last to the first, each weight goes to the number that comes closest to undoing what the later ones got wrong in the products
with the inputs. Also: how much smaller do the errors of the products get? usage: feedback_against_numpy.py LIBRARY"""
import ctypes as C, sys

import numpy as np

lib = C.CDLL(sys.argv[1]); P, L = C.c_void_p, C.c_long; at = lambda a: a.ctypes.data
lib.card.argtypes = lib.ram.argtypes = [L]; lib.card.restype = lib.ram.restype = P; lib.move.argtypes = [P, P, L]; lib.cholesky.argtypes = [P, P, P, L, C.c_double]
lib.round_matrix.argtypes = [P, L, L, C.c_int, P, P, P, P, P]
r = np.random.default_rng(3); out, n, rows = 48, 576, 4000                      # more than two blocks of the factor
mix = r.standard_normal((n, n)) * (1 / (1 + np.arange(n)) ** .7); X = (r.standard_normal((rows, n)) @ mix.T).astype(np.float32); W = (r.standard_t(5, (out, n)) * .03).astype(np.float32)
S = X.T.astype(np.float64) @ X; ridge = .01 * np.trace(S) / n; F = np.linalg.cholesky(S + ridge * np.eye(n))

g = S.astype(np.float32); here = lib.card(n * n); lib.move(here, at(g), n * n); inverse = lib.card(n * 256); near = lib.ram(n * 256); ok = lib.cholesky(here, inverse, near, n, ridge); f = np.zeros((n, n), np.float32); lib.finish(); lib.move(at(f), here, n * n)
apart = np.abs(np.tril(f) - F).max() / np.abs(F).max(); mine, step = W.copy(), np.zeros(out * n // 32, np.float16); code = np.zeros(out * n // 8, np.uint32); lib.round_matrix(at(mine), out, n, 4, None, here, near, at(code), at(step))


def written_out(w):
    e, q, F_ = np.zeros(n), np.zeros(n), F
    for a in range(n - 32, -1, -32):
        p = e[a + 32:] @ F_[a + 32:, a:a + 32]; l = F_[a:a + 32, a:a + 32]; free = np.zeros(32)
        for j in range(31, -1, -1): free[j] = -(p[j] + free[j + 1:] @ l[j + 1:, j]) / l[j, j]
        c = w[a:a + 32] - free; most = c[np.abs(c).argmax()]; best = (np.inf,)
        for i in range(-9, 10):
            s = float(np.float16(-most / (8 + .1 * i))); now, k = np.zeros(32), np.zeros(32); cost = 0
            for j in range(31, -1, -1):
                sofar = p[j] + now[j + 1:] @ l[j + 1:, j]; k[j] = np.clip(np.floor((w[a + j] + sofar / l[j, j]) / s + .5), -8, 7); now[j] = w[a + j] - k[j] * s; cost += (sofar + now[j] * l[j, j]) ** 2
            if cost < best[0]: best = (cost, k * s, now)
        q[a:a + 32], e[a:a + 32] = best[1:]
    return q


true = np.stack([written_out(w.astype(np.float64)) for w in W]); same = (np.abs(mine - true) < 1e-7).mean(); use = (X ** 2).sum(0); use = (use / use.mean() + .01).astype(np.float32)
scales, plain = W.copy(), W.copy(); lib.round_matrix(at(scales), out, n, 4, at(use), None, None, None, None); lib.round_matrix(at(plain), out, n, 4, None, None, None, None, None)
error = lambda q: float(((X @ (q - W).T) ** 2).sum() / ((X @ W.T) ** 2).sum()); e = [error(q) for q in (plain, scales, mine, true)]
W4 = np.zeros_like(W); c = lib.card(out * n); lib.unpack.argtypes = [P, P, P, L]; lib.unpack(c, (lambda p: (lib.move(p, at(code), code.size), p)[1])(lib.card(code.size)), (lambda p: (lib.move(p, at(step), step.size // 2), p)[1])(lib.card(step.size // 2)), out * n // 32); lib.finish(); lib.move(at(W4), c, out * n)
good = dict(factor=apart < 1e-4 and ok == 1, same_numbers=same > .98, products=e[2] < .6 * e[1] and abs(e[2] - e[3]) < .02 * e[3], packed=bool((W4 == mine).all()))
print(f"  factor apart {apart:.1e}; {100 * same:.2f}% of the numbers are the same as numpy's; error of the products: plain {e[0]:.5f}, scales {e[1]:.5f}, feedback {e[2]:.5f} (numpy {e[3]:.5f}); packed numbers equal: {good['packed']}")
print("feedback:", "PASS" if all(good.values()) else f"FAIL {good}"); sys.exit(int(not all(good.values())))
