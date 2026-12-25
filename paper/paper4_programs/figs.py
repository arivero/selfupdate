"""Figure 1 of paper 4: how much one memory holds. From capacity.jsonl, capacity_lines.jsonl, depth_small.jsonl"""
import json, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from places import ROOT; N = str(ROOT / "paper/paper4_data") + "/"; OUT = str(ROOT / "paper/figs") + "/"; BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"; INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": "Fira Sans", "font.size": 9, "axes.edgecolor": "#b9b9b9", "axes.linewidth": .8, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 0, "axes.titlesize": 9.5, "axes.titleweight": "medium", "axes.titlelocation": "left", "axes.titlepad": 10})
def save(f, n): f.savefig(OUT + n + ".pdf"); f.savefig(OUT + n + ".png", dpi=220); plt.close(f)
W = dict(fc="white", ec="none", pad=1.2)
def grid(a): a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True)
def line(a, x, y, c, **k): a.plot(x, y, color=c, lw=2, solid_capstyle="round", solid_joinstyle="round", **k)
from matplotlib.ticker import NullLocator
rows = lambda f: [json.loads(l) for l in open(N + f)]
def marks(a, x, y, c, dashed=False): a.plot(x, y, color=c, lw=2, marker="o", ms=5.5, mec="white", mew=1.2, zorder=3, clip_on=False, ls=(0, (4, 2)) if dashed else "-", solid_capstyle="round")
def axis(a, xs, labels, title, xlab): a.set_xscale("log", base=2); a.set_xticks(xs); a.set_xticklabels(labels); a.xaxis.set_minor_locator(NullLocator()); a.set_ylim(0, 108); a.set_yticks([0, 25, 50, 75, 100]); a.set_yticklabels(["0", "25", "50", "75", "100%"]); grid(a); a.set_title(title, loc="left", fontsize=9, fontweight="medium", linespacing=1.25); a.set_xlabel(xlab)
f, (a, b, c) = plt.subplots(1, 3, figsize=(6.9, 3.0), gridspec_kw=dict(wspace=.3))
C = [r for r in rows("capacity.jsonl") if r["model"].startswith("Smol") and r["teacher"] == "shown"]
for conf, col, t, xy in (("r576", BLUE, "all 1,536\nunits", (5000, 66)), ("m768", ORANGE, "half", (2130, 78)), ("m384", AQUA, "quarter", (1440, 6))):
    R = sorted((r["tokens_text"], 100*r["exact"]/r["passages"]) for r in C if r["config"] == conf); marks(a, *zip(*R), col); a.text(*xy, t, fontsize=8.2, linespacing=1.1, zorder=4)
xs = sorted({r["tokens_text"] for r in C if r["config"] == "r576"}); axis(a, xs, [f"{x/1000:.1f}k" for x in xs], "SmolLM2: fewer units,\nless text", "tokens of text")
L = rows("capacity_lines.jsonl")
for m, conf, col, t, xy in (("SmolLM2-135M", "r576", BLUE, "SmolLM2\n30 blocks", (415, 57)), ("GPT-1", "r768", ORANGE, "GPT-1\n12 blocks", (190, 26))):
    R = sorted((r["passages"], 100*r["exact"]/r["passages"]) for r in L if r["model"] == m and r["config"] == conf and r["passages"] >= 100); marks(b, *zip(*R), col); b.text(*xy, t, fontsize=8.2, linespacing=1.1, bbox=W, zorder=4)
axis(b, [100, 200, 400, 700], ["100", "200", "400", "700"], "GPT-1 has twice the units\nand holds less", "lines of verse")
D = rows("depth_small.jsonl")
for n, rule, col, t, xy, dash in ((8, "own", BLUE, "8 blocks", (50, 86), False), (4, "own", ORANGE, "4 blocks", (62, 45), False), (8, "teacher", BLUE, None, None, True), (4, "teacher", ORANGE, None, None, True)):
    R = sorted((r["facts"], 100*r["share"]) for r in D if r["blocks"] == n and r["rule"] == rule); marks(c, *zip(*R), col, dash)
    if t: c.text(*xy, t, fontsize=8.2, zorder=4)
c.text(88, 12, "dashed:\nteacher's\nstates", fontsize=7.4, linespacing=1.1, zorder=4)
axis(c, [16, 32, 64, 128, 256], ["16", "32", "64", "128", "256"], "Depth helps only if blocks\nread each other", "invented facts")
f.subplots_adjust(left=.062, right=.985, top=.83, bottom=.155); save(f, "paper4_fig1")
