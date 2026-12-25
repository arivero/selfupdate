"""Does this solver give what paper 4's solver gives?
usage: validate.py ridge              the refined 32-bit solution against 64 bits throughout, on keys with a wide spectrum
       validate.py climb MODEL N      the final states of one student against the whole model with the same memory switched on, and greedy recitation against the first-choice score"""
import sys
from bigmem import *

if sys.argv[1] == "ridge":
    torch.manual_seed(0)
    for M, T, H in ((1536, 3000, 576), (3072, 2500, 1024), (3072, 12000, 1024)):
        s = torch.logspace(0, -4, M, device=DEV); Q = torch.linalg.qr(torch.randn(M, M, device=DEV))[0]
        q = (torch.randn(T, M, device=DEV) * s) @ Q.T; c = q @ torch.randn(M, H, device=DEV) * .1 + .01 * torch.randn(T, H, device=DEV)
        for lam in (1e-5, 1e-3):
            t = time.time(); D, l_, n, res = ridge([(q, c)], lam); torch.cuda.synchronize(); t1 = time.time() - t
            t = time.time(); G = q.double().T @ q.double(); G.diagonal().add_(lam * G.diagonal().mean()); D2 = torch.cholesky_solve(q.double().T @ c.double(), torch.linalg.cholesky(G)); torch.cuda.synchronize(); t2 = time.time() - t
            f, f2 = q.double() @ D.double(), q.double() @ D2; print(f"M {M} rows {T} ridge {lam:g}: fitted values differ by {((f - f2).norm() / f2.norm()).item():.1e}, solutions by {((D - D2).norm() / D2.norm()).item():.1e}; error left {((f - c).norm() / c.norm()).item():.6f} against {((f2 - c).norm() / c.norm()).item():.6f}; {n} refinements to {res:.0e}; {t1:.2f}s against {t2:.2f}s", flush=True)
else:
    from capacity import taught
    net, N = Net(sys.argv[2]), int(sys.argv[3]); P = taught(net)[:N]; I = [net.shown(p["key"], p["text"]) for p in P]
    s = Student(net, "x", I, range(N), rank=256); out, info = climb(net, I, [s], every=100); print("student", tally(out["x"]), "teacher", tally(out["teacher"]), info)
    w = Whole(net); w.put(s.mem); G, ok = w.recite(I); print("whole model with the memory on, greedy:", sum(ok), "of", N, "| the same items as in the sweep:", [bool(out["x"][i].all()) for i in range(N)] == ok); print(net.tok.decode(G[0])[:200])
    w.put(); G, ok = w.recite(I[:4]); print("memory off:", sum(ok), "of 4 |", net.tok.decode(G[0])[:120])
