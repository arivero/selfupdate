"""Figures of paper 5, from ../paper5_data. Style and colours of paper 4; the models are one ordered family, so they get one hue from light to dark."""
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from pathlib import Path
from matplotlib.ticker import NullLocator
ROOT = Path(__file__).resolve().parents[2]; DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper/paper5_data"; OUT = ROOT / "paper/figs"
INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"; MODEL = {"SmolLM2-135M-Instruct": ("SmolLM2-135M", "#9cc7f5"), "Qwen3-0.6B": ("Qwen3-0.6B", "#5aa0ea"), "Qwen3-1.7B": ("Qwen3-1.7B", "#1f6fd0"), "Qwen3-4B": ("Qwen3-4B", "#0b3c7d")}
plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#b9b9b9", "axes.linewidth": .8, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 9.5, "axes.titleweight": "medium", "axes.titlelocation": "left", "axes.titlepad": 10})
rows = lambda f: [json.loads(l) for l in open(DATA / f)] if (DATA / f).exists() else []
def save(f, n): f.savefig(OUT / f"{n}.pdf"); f.savefig(OUT / f"{n}.png", dpi=220); plt.close(f)
def marks(a, x, y, c, **k): a.plot(x, y, color=c, lw=2, marker="o", ms=5.5, mec="white", mew=1.2, zorder=3, clip_on=False, solid_capstyle="round", **k)
def pct(a): a.set_ylim(0, 104); a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(["0", "25", "50", "75", "100%"]); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)


def capacity():
    C = {(r["model"], r["job"]): r for r in rows("capacity.jsonl")}.values(); f, ax = plt.subplots(1, 2, figsize=(6.9, 3.1), sharey=True, gridspec_kw=dict(wspace=.1))
    for m, (name, col) in MODEL.items():
        R = sorted((r["tokens_text"], 100 * r["exact"] / r["passages"], r["units"] * r["blocks"]) for r in C if r["model"] == m and r["rank"] == "full" and not r["mu"] and r["inputs"] == "own" and r["ridge"] == 1e-5 and r["blocks_used"] == r["blocks"] and r["job"].isdigit())
        if not R: continue
        marks(ax[0], [r[0] for r in R], [r[1] for r in R], col, label=name); marks(ax[1], [r[0] / r[2] for r in R], [r[1] for r in R], col)
    for a in ax: a.set_xscale("log", base=2); a.xaxis.set_minor_locator(NullLocator()); pct(a)
    ax[0].set_xticks([1500, 3000, 6000, 12000, 24000]); ax[0].set_xticklabels(["1.5k", "3k", "6k", "12k", "24k"]); ax[0].set_xlabel("tokens of text in one memory"); ax[0].set_title("Passages recited word for word"); ax[0].legend(frameon=False, fontsize=8, loc="lower left", handlelength=1.4)
    ax[1].set_xticks([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4]); ax[1].set_xticklabels(["1/64", "1/32", "1/16", "1/8", "1/4"]); ax[1].set_xlabel("tokens per MLP unit and block"); ax[1].set_title("The same, per unit of the model"); f.subplots_adjust(left=.062, right=.985, top=.87, bottom=.155); save(f, "paper5_fig1")


def damage(jobs=("32r256", "32r256u0.01", "32r256u0.1", "32r256u1", "32r256u10")):
    C = {(r["model"], r["job"]): r for r in rows("capacity.jsonl")}; D = {(r["model"], r["memory"]): r for r in rows("damage.jsonl")}; f, ax = plt.subplots(1, 2, figsize=(6.9, 3.3), sharey=True, gridspec_kw=dict(wspace=.1)); kept = lambda d: 100 * sum(d[k][0] / d[k][1] for k in ("reading", "known", "copy")) / 3
    for a, J, t in ((ax[0], [j.replace("32r", "8r") for j in jobs if j != "32r256u0.01"], "8 passages"), (ax[1], jobs, "32 passages")):
        for m, (name, col) in MODEL.items():
            X = [(100 * C[m, j]["exact"] / C[m, j]["passages"], kept(D[m, j]), C[m, j]["mu"]) for j in J if (m, j) in C and (m, j) in D]
            if X: marks(a, [x for x, _, _ in X], [y for _, y, _ in X], col, label=name)
        pct(a); a.set_xlim(-2, 104); a.set_xticks([0, 25, 50, 75, 100]); a.set_xticklabels(["0", "25", "50", "75", "100%"]); a.set_xlabel("passages recited word for word"); a.set_title(t)
    ax[1].legend(frameon=False, fontsize=8, loc="lower left", handlelength=1.4); f.subplots_adjust(left=.062, right=.985, top=.88, bottom=.15); save(f, "paper5_fig2")


if __name__ == "__main__":
    capacity(); damage()
