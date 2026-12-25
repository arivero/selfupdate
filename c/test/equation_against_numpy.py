"""The C solver of the ridge equation against numpy in 64 bits, on rows with a spectrum as steep as a real one. usage: equation_against_numpy.py LIBRARY
PASS: fitted values within 1e-4 (the limit of the Python solver of paper 5) or, for a smaller rank, 2%; the cost at most one part in a million above the best."""
import ctypes as C, sys, time
import numpy as np

lib = C.CDLL(sys.argv[1]); P = C.POINTER(C.c_float); L = C.c_long; lib.equation.argtypes = [P, P, L, L, L, C.c_double, L, P, P, C.POINTER(C.c_double)]; p = lambda a: a.ctypes.data_as(P); r = np.random.default_rng(3); wrong = 0
for rows, M, H, rank in ((3000, 700, 96, 96), (9000, 1536, 200, 200), (9000, 1536, 200, 40), (600, 1100, 128, 30)):
    k = min(rows, M); scale = np.exp(-np.arange(M) / M * 7.0) * 30; mix = np.linalg.qr(r.standard_normal((M, M)))[0]
    q = ((r.standard_normal((rows, M)) * scale) @ mix).astype(np.float32); c = (q @ (r.standard_normal((M, H)) * np.exp(-np.arange(H) / 30)) * .1 + r.standard_normal((rows, H))).astype(np.float32)
    A, B, rest = np.empty((M, rank), np.float32), np.empty((rank, H), np.float32), C.c_double(); t = time.perf_counter(); n = lib.equation(p(q), p(c), rows, M, H, 1e-5, rank, p(A), p(B), C.byref(rest)); t = time.perf_counter() - t
    Q, Y = q.astype(float), c.astype(float); G = Q.T @ Q; ridge = 1e-5 * np.trace(G) / M; G += ridge * np.eye(M); D = np.linalg.solve(G, Q.T @ Y)
    if rank < H:
        w, V = np.linalg.eigh(D.T @ G @ D); V = V[:, -rank:]; D = D @ V @ V.T
    cost = lambda D: ((Q @ D - Y) ** 2).sum() + ridge * (D ** 2).sum(); mine = A.astype(float) @ B.astype(float)
    far = np.linalg.norm(Q @ (mine - D)) / np.linalg.norm(Q @ D); more = cost(mine) / cost(D) - 1; ok = far < (1e-4 if rank == H else 2e-2) and more < 1e-6; wrong += not ok
    print(f"{rows} rows, {M} unknowns, {H} columns, rank {rank}: {n} steps, residual {rest.value:.0e}, fitted values differ by {far:.1e}, cost higher by {more:.1e}, {t:.2f} s", "PASS" if ok else "FAIL")

# experts: every row visits k of E small maps; the reference is the full system with E U unknowns
class Visits(C.Structure):
    _fields_ = [("rows", L), ("first", C.POINTER(L)), ("from_", P), ("where", P), ("q", P), ("c", P), ("qs", C.c_float), ("cs", C.c_float)]
lib.card.restype = P; lib.card.argtypes = [C.c_size_t]; lib.move.argtypes = [P, P, C.c_size_t]; lib.equation_experts.argtypes = [C.POINTER(Visits), L, L, L, L, L, C.c_double, C.c_int, C.c_double, P, C.POINTER(C.c_double)]
def put(a):
    a = np.ascontiguousarray(a, np.float32); d = lib.card(a.size); lib.move(d, p(a), a.size); return d
import os
for way, E, k, U, H, rows, parts in [(w, *x) for w in ("written out", "iterated") for x in ((12, 3, 40, 30, 900, 2), (32, 8, 48, 24, 2500, 3), (12, 3, 40, 30, 300, 1), (32, 8, 48, 24, 1200, 3))]:
    os.environ.pop("EQUATION_ITERATE", 0) if way[0] == "w" else C.CDLL(None).setenv(b"EQUATION_ITERATE", b"1", 1)
    scale = np.exp(-np.arange(U) / U * 6) * 5; mix = np.linalg.qr(r.standard_normal((U, U)))[0]; full, right, batches = [], [], []; pop = np.exp(-np.arange(E) / 8)
    for _ in range(parts):
        n = rows // parts; who = np.argsort(-(np.log(pop) + r.gumbel(size=(n, E))), 1)[:, :k]; q = ((r.standard_normal((n, k, U)) + .8 * r.standard_normal((n, 1, U))) * scale) @ mix * r.random((n, k, 1)); c = r.standard_normal((n, H)) + q[:, 0] @ r.standard_normal((U, H)) * .2
        order = np.argsort(who.ravel(), kind="stable"); where = np.empty(n * k); where[order] = np.arange(n * k); first = np.concatenate([[0], np.cumsum(np.bincount(who.ravel(), minlength=E))]); f = np.zeros((n, E, U)); np.put_along_axis(f, who[:, :, None], q, 1)
        full.append(f.reshape(n, -1)); right.append(c); batches.append(Visits(n, (L * (E + 1))(*first), put(order // k), put(where), put(q.reshape(-1, U)[order]), put(c)))
    F, Y = np.concatenate(full), np.concatenate(right); G = F.T @ F; ridge = 1e-5 * np.trace(G) / (E * U); D = np.linalg.solve(G + ridge * np.eye(E * U), F.T @ Y); d = lib.card(E * U * H); rest = C.c_double(); t = time.perf_counter()
    n = lib.equation_experts((Visits * parts)(*batches), parts, E, k, U, H, 1e-5, 400, 0.0, d, C.byref(rest)); mine = np.empty((E * U, H), np.float32); lib.move(p(mine), d, mine.size); t = time.perf_counter() - t; mine = mine.astype(float)
    cost = lambda D: ((F @ D - Y) ** 2).sum() + ridge * (D ** 2).sum(); far = np.linalg.norm(F @ (mine - D)) / np.linalg.norm(F @ D); more = cost(mine) / cost(D) - 1; ok = far < 1e-3 and more < 1e-6; wrong += not ok
    print(f"{way}: {rows} rows, {k} of {E} experts with {U} units: {n} steps, residual {rest.value:.0e}, fitted values differ by {far:.1e}, cost higher by {more:.1e}, {t:.2f} s", "PASS" if ok else "FAIL")
sys.exit(wrong)
