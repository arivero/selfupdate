"""The tables of paper 5 in Markdown, from the result files. usage: tables.py [DATA FOLDER]"""
import json, sys
from pathlib import Path
D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "paper5_data"
rows = lambda f: [json.loads(l) for l in open(D / f)] if (D / f).exists() else []
C = {(r["model"], r["job"]): r for r in rows("capacity.jsonl") + rows("train.jsonl")}
X, EXACT = {}, {}
for r in rows("damage.jsonl"):                 # repeats in full 32 bits are kept apart, as a check
    k = r["model"], r["memory"]
    if r.get("arithmetic") == "32 bits": EXACT[k] = r
    else: X[k] = r
MODELS = ("SmolLM2-135M-Instruct", "Qwen3-0.6B", "Qwen3-1.7B", "Qwen3-4B"); NAME = {"SmolLM2-135M-Instruct": "SmolLM2-135M"}; name = lambda m: NAME.get(m, m)
pc = lambda x: f"{100 * x[0] / x[1]:.0f}"


def capacity():
    print("\n**Capacity.** Passages recited word for word by one memory (share of right tokens).\n"); have = [m for m in MODELS if any(k[0] == m for k in C)]
    N = sorted({int(j) for m, j in C if j.isdigit()}); print("| Passages | Tokens of text | " + " | ".join(name(m) for m in have) + " |"); print("|---|---|" + "---|" * len(have))
    for n in N:
        r = [C.get((m, str(n))) for m in have]; t = next(x["tokens_text"] for x in reversed(r) if x)
        print(f"| {n} | {t:,} | " + " | ".join("" if x is None else f"{x['exact']}" + ("" if x["exact"] == n else f" ({100 * x['tokens_right']:.1f}%)") for x in r) + " |")


def damage(jobs, label):
    print(f"\n**Damage.** {label}\n\n| Memory that is on | Model | Recited | Tokens right | Questions on a passage | Known facts | Copied sentences | Same next word in prose | KL | Benchmark |\n|---|---|---|---|---|---|---|---|---|---|")
    for j in jobs:
        for m in MODELS:
            d, c = X.get((m, j)), C.get((m, j))
            if d: print(f"| {j} | {name(m)} | " + (f"{c['exact']} of {c['passages']} | {100 * c['tokens_right']:.1f}%" if c else " | ") + f" | {pc(d['reading'])}% | {pc(d['known'])}% | {pc(d['copy'])}% | {100 * d['prose']['same']:.0f}% | {d['prose']['kl']:.2f} | {100 * d['standard']['macro']:.1f} |")


if __name__ == "__main__":
    capacity(); damage(["none"], "The untouched models."); damage(["8r256", "8r256u0.1", "8r256u1", "8r256u10", "32r256", "32r256u0", "32r256u0.01", "32r256u0.1", "32r256u1", "32r256u10", "128r512", "128r512u0.1", "128r512u1"], "The equation.")
    damage(sorted({j for m, j in X if "s" in j}, key=lambda j: (int(j.split("s")[0]), j)), "Training."); damage(sorted({j for m, j in X if "a" in j and "s" not in j}), "The equation in some blocks only.")
