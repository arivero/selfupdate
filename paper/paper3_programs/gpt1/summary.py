"""Every GPT-1 number, from the logs in ../../paper3_data and from new runs in this folder."""
D = "../../paper3_data/"
import json, os
def rows(f): return [json.loads(l) for l in open(f)] if os.path.exists(f) else []
print("== trained LoRA")
for r in rows(D + "gpt1_training.jsonl") + rows("runs.jsonl"):
    h = r["hist"][-1]; first = next((e for e in r["hist"] if e["exact"] > 0), None)
    print(f"{r['rule']:4s} rank {r['r']} lr {r['lr']:g} n{r['n']:3d} s{r['seed']} anchor {r['anchor']:g} | step {h['step']:4d} exact {h['exact']*r['n']:5.1f}/{r['n']} tokens {h['tf']:.3f} left {h.get('left') and round(h['left'],4)} last-layer gap {h['gap'][-1]:.3f} | ppl {r['base_ppl']:.1f}->{h['ppl']:.1f} kl {h['kl']:.3f} same top word {h['agree']:.3f} | first recital at step {first and first['step']} left {first and first.get('left') and round(first['left'],3)} | {r['probe']}")
print("== solved, no training")
seen = {}
for r in rows(D + "gpt1_solver.jsonl") + rows("closed.jsonl"):
    k = (r["law"] + (" on trained" if r.get("start") else ""), r["n"], r["seed"], r["mu"], r["lam"], r["rows"], r.get("rank", 768), r.get("pre", 1), r["passes"]); seen.setdefault(k, []).append(r)
for k, v in sorted(seen.items(), key=lambda x: (x[0][1], x[0][2], str(x[0]))):
    r = v[-1]; ex = sorted({round(x["exact"], 4) for x in v}); p = next((x["probe"] for x in v if x.get("probe")), "")
    print(f"{k[0]:7s} n{k[1]:3d} s{k[2]} mu {k[3]:<5g} lam {k[4]:g} rows {k[5]} rank {k[6]} preambles {k[7]} passes {k[8]} | tokens {r['tokens']} exact {[round(e*k[1],2) for e in ex]}/{k[1]} tok {r['tf']:.3f} | ppl {r['ppl']:.1f} kl {r['kl']:.3f} same top word {r['agree']:.3f} | {r['seconds']} s {p}")
