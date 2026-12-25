"""Table 4 of paper 5 (training) in Markdown. usage: table4.py [DATA FOLDER]"""
import sys; from tables import *
share = lambda x: f"{100 * x:.1f}%" if x < .9995 else f"{100 * x:.2f}%"


def table4():
    print("| Model | Blocks taught | Steps per block | Similar requests protected | Recited | Questions on a passage | Known facts | Copied sentences | Same next word | Benchmark (untouched) |\n|---------|------|-----------|--------|---------|-------|------|-------|-----|---------|")
    for m in MODELS:
        for j in ("32r256u1", "32s400r64", "32s400r64u1", "32s400r64u1a16-30", "32s400r64u1a15-28", "32s1000r64u1", "32s1000r64u1n", "32s1000r64u1a15-28n", "32s800r64u1a15-28n", "32s800r64u1a19-36n", "32s400r256u1d"):
            d, c = X.get((m, j)), C.get((m, j))
            if not d or not c: continue
            b = X[m, "none"]["standard"]["macro"]; eq = "s" not in j; a = j.split("a")[1].rstrip("n").replace("-", " to ") if "a" in j else "all"
            print(f"| {name(m)} | {a} | " + ("*equation*" if eq else str(c["steps"]) + (", no ordinary text" if not c["mu"] else "") + (", one matrix" if j.endswith("d") else "")) + f" | {'yes' if j.endswith('n') else 'no'} | {c['exact']}" + ("" if c["exact"] == 32 else f" ({share(c['tokens_right'])})") + f" | {pc(d['reading'])}% | {pc(d['known'])}% | {pc(d['copy'])}% | {100 * d['prose']['same']:.0f}% | {100 * d['standard']['macro']:.1f} ({100 * b:.1f}) |")
if __name__ == "__main__": table4()
