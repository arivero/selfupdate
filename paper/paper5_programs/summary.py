"""One line per memory: how much it recites and what it leaves of the model. usage: summary.py [MODEL]"""
import json, os, sys
W = os.environ.get("PAPER5_WORK", "work") + "/"; only = sys.argv[1] if len(sys.argv) > 1 else ""
rows = lambda f: [json.loads(l) for l in open(W + f)] if os.path.exists(W + f) else []
C = {(r["model"], r["job"]): r for r in rows("capacity.jsonl") + rows("train.jsonl")}; D = {}
for r in rows("damage.jsonl"): D[r["model"], r["memory"]] = r
pc = lambda x: f"{100 * x[0] / x[1]:5.0f}"
print(f"{'model':22s}{'memory':16s}{'recited':>9s}{'tokens':>8s} | {'read':>5s}{'know':>5s}{'copy':>5s} | {'prose':>5s}{'chat':>5s}{'Span.':>6s} | {'KL':>6s} | {'bench':>6s}")
for (m, j), d in D.items():
    if only and only != m: continue
    c = C.get((m, j)); a = f"{c['exact']:4d}/{c['passages']:<4d}{100 * c['tokens_right']:7.2f}" if c else " " * 16
    print(f"{m:22s}{j:16s}{a} | {pc(d['reading'])}{pc(d['known'])}{pc(d['copy'])} | {100 * d['prose']['same']:5.0f}{100 * d['chat']['same']:5.0f}{100 * d['Spanish']['same']:6.0f} | {d['prose']['kl']:6.2f} | {100 * d['standard']['macro']:6.1f}")
