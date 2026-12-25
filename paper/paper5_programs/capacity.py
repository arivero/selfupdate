"""How much text does one memory hold in this model?
usage: capacity.py MODEL scan                 which of the 420 passages does the teacher copy without an error?
       capacity.py MODEL JOB[,JOB...] [save]  JOB = N passages, then any of rR (rank), uMU (weight of ordinary text), wW (its windows of 128 tokens), lLAM (ridge), aFROM-TO or a2 (an equation only in these blocks, counted from 1, or in every second one), t (blocks read the teacher's states, v4.6's rule)
       e.g. capacity.py Qwen3-0.6B 32r256,32r256u0.1w384 save"""
import re, sys
from bigmem import *

KEEP = 300                                     # passages from number 300 on are in no memory; damage.py asks about them


def taught(net):
    """The passages of paper 4's list that this model's teacher copies without an error, in the paper's order."""
    P = passages(); f = WORK / f"scan_{net.name}.json"; f = f if f.exists() else WORK / "scan_Qwen3-0.6B.json"      # the larger Qwen3 models get the passages of the smallest; every run reports how well its teacher copied
    right = json.loads(f.read_text())["right"]
    return [p for p in P if p["right"] and p["n"] in set(right)]


def parse(job):
    g = re.fullmatch(r"(\d+)(?:r(\d+))?(?:u([\d.]+))?(?:w(\d+))?(?:l([\d.]+(?:e-?\d+)?))?(?:a(\d+)(?:-(\d+))?)?(t)?", job)
    assert g, job
    return dict(N=int(g[1]), rank=int(g[2]) if g[2] else None, mu=float(g[3] or 0), W=int(g[4] or 384), lam=float(g[5] or 1e-5), active=None if not g[6] else (lambda n: set(range(int(g[6]) - 1, int(g[7]))) if g[7] else set(range(int(g[6]) - 1, n, int(g[6])))), inputs="teacher" if g[8] else "own")


if __name__ == "__main__":
    net = Net(sys.argv[1]); big = net.M >= 6000
    if sys.argv[2] == "scan":
        P = passages(); I = [net.shown(p["key"], p["text"]) for p in P]
        out, info = climb(net, I, [], teacher_on=range(len(I)), every=100)
        ok = out["teacher"]; right = [P[i]["n"] for i in range(len(P)) if bool(ok[i].all())]
        (WORK / f"scan_{net.name}.json").write_text(json.dumps(dict(model=net.name, right=right, **{k: v for k, v in tally(ok).items()}, **info)))
        print("SCAN", net.name, tally(ok), "| also right in SmolLM2:", sum(p["right"] and p["n"] in set(right) for p in P), info, flush=True); sys.exit()
    P = taught(net)[:KEEP]; jobs = {j: parse(j) for j in sys.argv[2].split(",")}; save = "save" in sys.argv[3:]
    I = [net.shown(p["key"], p["text"]) for p in P[:max(j["N"] for j in jobs.values())]]
    win = {w: ordinary(net, w) for w in {j["W"] for j in jobs.values() if j["mu"] > 0}}; assert len(win) <= 1, "one set of ordinary windows per sweep"
    S = [Student(net, n, I, range(j["N"]), rank=j["rank"], mu=j["mu"], lam=j["lam"], inputs=j["inputs"], windows=win.get(j["W"]), active=j["active"] and j["active"](net.n)) for n, j in jobs.items()]
    out, info = climb(net, I, S, keep=save)
    t_ = tally(out["teacher"]); print("teacher", t_, info, flush=True)
    for s in S:
        j = jobs[s.name]; t = tally(out[s.name])
        row = dict(model=net.name, job=s.name, passages=j["N"], units=net.M, blocks=net.n, rows_seen=s.rows, tokens_text=t["tokens"], rank=j["rank"] or "full", mu=j["mu"], windows=j["W"] if j["mu"] else 0, ridge=j["lam"], inputs=j["inputs"], blocks_used=len(s.active) if s.active else net.n,
                   exact=t["exact"], tokens_right=t["tokens_right"], left_mid=round(s.left[net.n // 2], 6), left_last=round(s.left[-1], 6), ordinary_moved=round(s.ordinary[-1], 5) if s.ordinary else None, teacher_exact=t_["exact"], teacher_of=t_["items"], sweep=info)
        print("CAPACITY", {k: v for k, v in row.items() if k not in ("model", "units", "blocks", "sweep")}, flush=True); note("capacity.jsonl", row)
        if save:
            save_memory(WORK / "mem" / net.name / f"{s.name}.pt", s.mem)
