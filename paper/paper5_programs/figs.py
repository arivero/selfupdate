"""Figures of paper 5, from ../paper5_data. Style and colours of paper 4; the models are one ordered family, so they get one hue from light to dark."""
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import NullLocator
ROOT = Path(__file__).resolve().parents[2]; DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper/paper5_data"; OUT = ROOT / "paper/figs"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"; MODEL = {"SmolLM2-135M-Instruct": ("SmolLM2-135M", "#9cc7f5"), "Qwen3-0.6B": ("Qwen3-0.6B", "#5aa0ea"), "Qwen3-1.7B": ("Qwen3-1.7B", "#1f6fd0"), "Qwen3-4B": ("Qwen3-4B", "#0b3c7d")}
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#b9b9b9", "axes.linewidth": .8, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 9.5, "axes.titleweight": "medium", "axes.titlelocation": "left", "axes.titlepad": 10})
rows = lambda f: [json.loads(l) for l in open(DATA / f)] if (DATA / f).exists() else []
def save(f, n): f.savefig(OUT / f"{n}.pdf"); f.savefig(OUT / f"{n}.png", dpi=220); plt.close(f)
def marks(a, x, y, c, **k): a.plot(x, y, color=c, lw=2, marker="o", ms=5.5, mec="white", mew=1.2, zorder=3, clip_on=False, solid_capstyle="round", **k)
def pct(a): a.set_ylim(0, 104); a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(["0", "25", "50", "75", "100%"]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)


def capacity():
    C = {(r["model"], r["job"]): r for r in rows("capacity.jsonl")}.values(); f, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), sharey=True, gridspec_kw=dict(wspace=.1))
    for m, (name, col) in MODEL.items():
        R = sorted((r["tokens_text"], 100 * r["exact"] / r["passages"], r["units"] * r["blocks"]) for r in C if r["model"] == m and r["rank"] == "full" and not r["mu"] and r["inputs"] == "own" and r["ridge"] == 1e-5 and r.get("blocks_used", r["blocks"]) == r["blocks"] and r["job"].isdigit())
        if not R: continue
        marks(ax[0], [r[0] for r in R], [r[1] for r in R], col, label=name); marks(ax[1], [r[0] / r[2] for r in R], [r[1] for r in R], col)
    for a in ax: a.set_xscale("log", base=2); a.xaxis.set_minor_locator(NullLocator()); pct(a)
    ax[0].set_xticks([1500, 3000, 6000, 12000, 24000]); ax[0].set_xticklabels(["1.5k", "3k", "6k", "12k", "24k"]); ax[0].set_xlabel("tokens of text in one memory"); ax[0].set_title("Passages recited word for word"); ax[0].legend(frameon=False, fontsize=8, loc="lower left", handlelength=1.4)
    ax[1].set_xticks([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4]); ax[1].set_xticklabels(["1/64", "1/32", "1/16", "1/8", "1/4"]); ax[1].set_xlabel("tokens of text per MLP unit of the model"); ax[1].set_title("The same, per unit of the model"); f.subplots_adjust(left=.062, right=.985, top=.87, bottom=.155); save(f, "paper5_fig1")


def damage():
    """Both sides of the trade for 32 passages: what is recited and what is left of the model, by the equation and by training."""
    C = {(r["model"], r["job"]): r for r in rows("capacity.jsonl") + rows("train.jsonl")}; D = {(r["model"], r["memory"]): r for r in rows("damage.jsonl")}; kept = lambda d: 100 * sum(d[k][0] / d[k][1] for k in ("reading", "known", "copy")) / 3
    f, ax = plt.subplots(1, 2, figsize=(6.9, 3.3), sharey=True, gridspec_kw=dict(wspace=.1)); point = lambda m, j: (100 * C[m, j]["exact"] / C[m, j]["passages"], kept(D[m, j]))
    for m, (name, col) in MODEL.items():
        X = [point(m, j) for j in (["32r256u0"] if (m, "32r256u0") in D else ["32r256"]) + ["32r256u0.1", "32r256u1", "32r256u10"] if (m, j) in C and (m, j) in D]
        if X: marks(ax[0], [x for x, _ in X], [y for _, y in X], col, label=name)
        T = [(j, *point(m, j)) for (mm, j) in D if mm == m and j.startswith("32s") and "u1" in j and not j.endswith("d") and (m, j) in C]
        for near, shape in ((False, "o"), (True, "D")):
            Y = [(x, y) for j, x, y in T if j.endswith("n") == near]
            if Y: ax[1].plot([x for x, _ in Y], [y for _, y in Y], ls="none", marker=shape, ms=7, mec="white", mew=1.2, color=col, clip_on=False, zorder=4)
    for a, t in ((ax[0], "The equation"), (ax[1], "Training, one block after the other")):
        pct(a); a.set_xlim(-2, 104); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(["0", "25", "50", "75", "100%"]); a.set_xlabel("passages recited word for word, of 32"); a.set_title(t)
    ax[0].legend(frameon=False, fontsize=8, loc="lower left", handlelength=1.4); ax[1].text(2, 8, "circles: ordinary text protected\ndiamonds: also requests like the taught ones", fontsize=7.6, color=INK2, linespacing=1.4)
    f.text(.012, .955, "abilities kept: mean of reading, facts and copying", fontsize=8, color=INK2); f.subplots_adjust(left=.062, right=.985, top=.82, bottom=.15); save(f, "paper5_fig2")


if __name__ == "__main__":
    capacity(); damage()
