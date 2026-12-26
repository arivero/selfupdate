"""How much of a text is learned: the distance the adapters can go (steps x learning rate) and the work that goes into it. SmolLM2-135M, 32 passages.
usage: steps_and_rates.py      reads ../paper6_data/steps_and_rates.jsonl and draws ../figs/steps_and_rates.png"""
import json, logging
from collections import defaultdict
from pathlib import Path

import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent; INK, INK2 = "#191919", "#666666"; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
WORK = ((.25, "#9cc5f5", "a quarter"), (.5, "#4a95e8", "half"), (1, "#0d4a94", "400 steps of 16 passages")); MARK = {32: "s", 16: "o", 8: "^", 4: "D", 2: "v"}
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b9b9b9", "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": .8, "axes.axisbelow": True})
G = defaultdict(list)
for l in open(HERE.parent / "paper6_data/steps_and_rates.jsonl"):
    r = json.loads(l)
    if r["passages"] == 2 * r["pieces"] and any(abs(r["work"] - w) < .01 for w, _, _ in WORK): G[r["work"], r["distance"], r["passages"]].append(r)
mean = lambda v, k: sum(r[k] for r in v) / len(v)
f, ax = plt.subplots(1, 2, figsize=(7.6, 3.7), gridspec_kw=dict(wspace=.24))
for a, key, title in ((ax[0], "error_left", "Error left in the last block"), (ax[1], "ordinary_moved", "How far ordinary text is moved")):
    for w, color, _ in WORK:
        ways = sorted({k[1] for k in G if k[0] == w}); by = {x: [v for k, v in G.items() if k[0] == w and k[1] == x] for x in ways}; m = [sum(mean(v, key) for v in by[x]) / len(by[x]) for x in ways]; a.plot(ways, m, color=color, lw=2, zorder=2)
        for (ww, x, b), v in G.items():
            if ww == w: a.plot([x], [mean(v, key)], MARK[b], color=color, ms=6.5, mec="white", mew=.9, zorder=3)
        if key == "error_left":
            for x, y in zip(ways, m):
                n = [r["recited"] for v in by[x] for r in v]; t = f"{min(n)}–{max(n)}" if min(n) < max(n) else f"{n[0]}"
                if w == 1: low = min(mean(v, key) for (ww, xx, b), v in G.items() if xx == x); a.annotate(t, (x, low), (0, -15), textcoords="offset points", ha="center", fontsize=7.8, color=INK)
                if w == .25: a.annotate(t, (x, y), (7, 5), textcoords="offset points", ha="left", fontsize=7.8, color=INK2)
    a.set_xscale("log", base=2); a.set_xticks([.2, .4, .8, 1.6, 3.2]); a.set_xticklabels(["0.2", "0.4", "0.8", "1.6", "3.2"]); a.minorticks_off(); a.set_xlim(.17, 3.9); a.set_title(title, loc="left", fontsize=9.8); a.set_xlabel("distance: steps × learning rate"); a.tick_params(length=0)
ax[0].set_yscale("log"); ax[0].set_yticks([.01, .02, .05, .1]); ax[0].set_yticklabels(["0.01", "0.02", "0.05", "0.1"]); ax[0].set_ylim(.0082, .125); ax[0].minorticks_off(); ax[1].set_ylim(.010, .021); ax[1].set_yticks([.010, .012, .014, .016, .018, .020])
ax[0].annotate("numbers: passages\nrecited, of 32", (.98, .96), xycoords="axes fraction", ha="right", va="top", fontsize=7.8, color=INK2)
f.text(.012, .975, "Steps × learning rate decides how much is learned, with 2 to 32 passages in a step", fontsize=11, va="top", fontweight="medium"); x = .012
f.text(x, .885, "work:", fontsize=8.5, color=INK2, va="center"); x += .052
for _, color, name in WORK: f.patches.append(plt.Rectangle((x, .8745), .013, .020, transform=f.transFigure, color=color)); t = f.text(x + .018, .885, name, fontsize=8.5, va="center"); x += .036 + t.get_window_extent(f.canvas.get_renderer()).width / f.bbox.width
x = max(x + .02, .55); t = f.text(x, .885, "passages in a step:", fontsize=8.5, color=INK2, va="center"); x += t.get_window_extent(f.canvas.get_renderer()).width / f.bbox.width + .018
for b, m in MARK.items(): f.lines.append(plt.Line2D([x], [.885], marker=m, color=INK2, ms=6, mec="white", mew=.8, transform=f.transFigure)); f.text(x + .012, .885, str(b), fontsize=8.5, va="center"); x += .052
f.subplots_adjust(left=.065, right=.985, top=.775, bottom=.135); o = HERE.parent / "figs/steps_and_rates.png"; f.savefig(o, dpi=200); print(o)
