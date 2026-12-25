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
sys.exit(wrong)
