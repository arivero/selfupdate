"""Figure 3 of paper 4: how far the student's states are from the teacher's after every block of SmolLM2, by input rule. From one_block_eval.jsonl"""
import json, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from places import ROOT; N = str(ROOT / "paper/paper4_data") + "/"; OUT = str(ROOT / "paper/figs") + "/"; BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#9aa1a9"; INK, INK2, GRID = "#191919", "#666666", "#e4e4e4"
plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 9, "axes.edgecolor": "#b9b9b9", "axes.linewidth": .8, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "xtick.major.size": 0, "ytick.major.size": 0, "ytick.minor.size": 0})
R = {r["mode"]: r for r in map(json.loads, open(N + "one_block_eval.jsonl")) if r["passages"] == 16 and "far" in r}
f, a = plt.subplots(figsize=(6.9, 2.75)); a.set_yscale("log"); a.grid(axis="y", color=GRID, lw=.8); a.set_axisbelow(True); a.set_xlim(1, 30); a.set_ylim(1e-4, 2)
for m, c, t, up in (("none", GRAY, "untouched", 6), ("sweep_teacher", ORANGE, "blocks taught apart, on\nthe teacher's states (v4.6)", -4), ("sweep", BLUE, "one after the other, on\nthe finished blocks below", 0)):
    if m not in R: print("missing", m); continue
    y = R[m]["far"]; a.plot(range(1, 31), y, color=c, lw=2, solid_capstyle="round", solid_joinstyle="round", clip_on=False); a.annotate(t, (30, y[-1]), xytext=(8, up), textcoords="offset points", va="center", fontsize=8.4, linespacing=1.1, annotation_clip=False)
a.set_xticks([1, 5, 10, 15, 20, 25, 30]); a.set_yticks([1e-4, 1e-3, 1e-2, .1, 1]); a.set_yticklabels(["0.01%", "0.1%", "1%", "10%", "100%"]); a.set_xlabel("after block"); a.set_title("Error of the student's states", loc="left", fontsize=9.5, fontweight="medium")
f.subplots_adjust(left=.07, right=.77, top=.9, bottom=.17); f.savefig(OUT + "paper4_fig3.pdf"); f.savefig(OUT + "paper4_fig3.png", dpi=200)
