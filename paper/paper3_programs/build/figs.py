"""The three figures of paper 3, from ../../paper3_data. usage: figs.py [1 2 3]   writes figs/*.png and figs/*.pdf"""
import json, sys, matplotlib; from pathlib import Path; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
HERE = Path(__file__).resolve().parent; D = str(HERE.parents[1]/"paper3_data") + "/"; OUT = str(HERE/"figs") + "/"; Path(OUT).mkdir(exist_ok=True); rows = lambda f: map(json.loads, open(D + f, encoding="utf-8")); BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9, "axes.edgecolor": "#b9b9b9", "axes.linewidth": .8, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 9.5, "axes.titleweight": "medium", "axes.titlelocation": "left", "axes.titlepad": 10})
def save(f, n): f.savefig(OUT + n + ".pdf"); f.savefig(OUT + n + ".png", dpi=220); plt.close(f)
W = dict(fc="white", ec="none", pad=1.2)
def grid(a): a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
def line(a, x, y, c, **k): a.plot(x, y, color=c, lw=2, solid_capstyle="round", solid_joinstyle="round", **k)
def curve(loss): return [(r["epoch"], r["left_block12"]) for r in rows("smollm2_training.jsonl") if r["set"] == "A" and r["hidden_loss"] == loss]
def fig1(n=200):
    o = json.load(open(D + "first_token.json")); f, (a, b) = plt.subplots(1, 2, figsize=(6.9, 2.75), gridspec_kw=dict(width_ratios=[1.15, 1], wspace=.3)); x = range(31)
    line(a, x, o["first"], ORANGE); line(a, x, o["median"], BLUE); a.set_yscale("log"); grid(a); a.set_xlabel("after block"); a.set_title("Mean square of the state"); a.set_xticks([0, 6, 12, 18, 24, 30]); a.set_xlim(0, 30.5); a.set_yticks([1e-2, 1, 1e2, 1e4, 1e6]); a.set_ylim(3e-3, 8e6)
    a.text(20.5, 2.1e6, "first token", ha="center"); a.text(19.5, 5.5, "median of the other tokens", ha="center")
    P, Q = curve("nmse")[:n], curve("row_nmse")[:n]; line(b, *zip(*P), ORANGE); line(b, *zip(*Q), BLUE); b.set_yscale("log"); grid(b); b.set_xlabel("pass over the 16 items"); b.set_title("Share of the starting loss left, block 12"); b.set_xticks([1, 5, 10, 15, 20, 25] if n <= 25 else [1, 50, 100, 150, 200]); b.set_xlim(1, n*1.015)
    lo, hi = min(v for _, v in Q), max(v for _, v in P); b.set_ylim(lo/6, hi*2.4); b.text(n, .19, "divided by the size of\nall tokens (nmse)", ha="right", va="bottom", linespacing=1.15, bbox=W); b.text(1+.04*n, lo/3.4, "each token by its own size (row_nmse)", ha="left", va="bottom", bbox=W)
    from matplotlib.ticker import FuncFormatter, NullLocator, LogLocator; b.yaxis.set_major_locator(LogLocator(10, numticks=6)); b.yaxis.set_minor_locator(NullLocator()); b.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); f.subplots_adjust(left=.065, right=.99, top=.87, bottom=.165); save(f, "paper3_fig1")
def fig2():
    f, a = plt.subplots(figsize=(6.9, 2.5)); a.set_xlim(0, 100); a.set_ylim(0, 36.2); a.axis("off"); H = 5.6
    def box(x, y, w, t, kind="data", H=H):
        fc, ec = dict(data=("white", "#b9b9b9"), base=("#dceafb", "#dceafb"), mem=("#fde3d6", "#fde3d6"))[kind]; a.add_patch(FancyBboxPatch((x, y-H/2), w, H, boxstyle="round,pad=0,rounding_size=1.1", fc=fc, ec=ec, lw=.9)); a.text(x+w/2, y, t, ha="center", va="center_baseline" if "\n" not in t else "center", fontsize=8.2, linespacing=1.1); return x+w
    def arrow(x0, x1, y): a.add_patch(FancyArrowPatch((x0+.5, y), (x1-.4, y), arrowstyle="-|>,head_width=2.2,head_length=3.6", lw=1, color=INK2, shrinkA=0, shrinkB=0))
    def row(y, name, items):
        a.text(0, y, name, va="center", fontsize=9, fontweight="medium", linespacing=1.15); x = 15.8
        for i, (w, t, k, gap) in enumerate(items):
            e = box(x, y, w, t, k)
            if i < len(items)-1: arrow(e, e+gap, y)
            x = e+gap
    row(32.3, "RAG", [(19.5, "passage + question", "data", 3), (16.5, "untouched model", "base", 3), (9, "answer", "data", 0)])
    row(20.8, "Taught questions", [(19.5, "question", "data", 3), (16.5, "memory on", "mem", 3), (9, "answer", "data", 0)]); a.text(68.8, 20.8, "only if this question was taught", va="center", fontsize=8.2, color=INK2)
    row(9.9, "Recite,\nthen read", [(9.6, "topics", "data", 3), (13.4, "memory on\nrecites them all", "mem", 3), (9.6, "passages", "data", 3), (19.5, "untouched model\nfinds one and reads it", "base", 3), (9, "answer", "data", 0)])
    m = 15.8+9.6+3+13.4+3+9.6+3+19.5/2; box(m-4.8, 1.75, 9.6, "question", "data", 3.3); a.add_patch(FancyArrowPatch((m, 3.6), (m, 9.9-H/2-.1), arrowstyle="-|>,head_width=2.2,head_length=3.6", lw=1, color=INK2, shrinkA=0, shrinkB=0))
    f.subplots_adjust(left=.005, right=.995, top=.995, bottom=.005); save(f, "paper3_fig2")
def fig3(L, top):
    f, a = plt.subplots(figsize=(6.9, 2.95)); x = [r["passages"] for r in L]; pc = lambda k: [100*r[k]/r["facts"] for r in L]; grid(a)
    a.axhline(top, color=INK2, lw=1.5, dashes=(6, 4), zorder=1); a.text(4, top+3, f"untouched model with the passage in its prompt, {top:.0f}%", va="bottom", color=INK2)
    for k, c, t, up in (("off", AQUA, "recite, then read; topic given", 3.6), ("chain_by_text", ORANGE, "the same, only the question given", -3.6), ("direct", BLUE, "memory asked directly", 0)):
        y = pc(k); line(a, x, y, c, marker="o", ms=7, mec="white", mew=1.6, zorder=3); a.text(x[-1]+.45, y[-1]+up, f"{y[-1]:.0f}%  {t}", va="center")
    a.set_xlim(3.6, 16.3); a.set_ylim(0, 114); a.set_xticks(x); a.set_xticklabels([f"{r['passages']}\n{r['tokens']:,}" for r in L], linespacing=1.35); a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(["0", "25", "50", "75", "100%"]); a.set_title("Never-taught questions answered right")
    a.annotate("passages in the memory\nand their tokens", (16.75, 0), xycoords="data", xytext=(0, -3.5), textcoords="offset points", va="top", color=INK2, linespacing=1.35, annotation_clip=False); f.subplots_adjust(left=.06, right=.635, top=.885, bottom=.175); save(f, "paper3_fig3")
if __name__ == "__main__":
    S = [r for r in rows("smollm2_scores.jsonl") if r["kind"] == "r"]; L = sorted((r for r in S if r["tag"] == "solved-free"), key=lambda r: r["passages"]); u = next(r for r in S if r["tag"] == "untouched" and r["set"] == "R16"); which = sys.argv[1:] or ["1", "2", "3"]
    if "1" in which: fig1()
    if "2" in which: fig2()
    if "3" in which: fig3(L, 100*u["open"]/u["facts"])
