"""How a lesson for all layers spreads over the depth of a model: depth.py OUT.png "NAME=FOLDER or FILE.tsv" ...      (the epochs.tsv of c/sweep; one panel for each model)"""
import logging, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, BLUE, PALE = "#191919", "#666666", "#2a78d6", "#dfe9f6"; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#cccccc"})
R = []
for a in sys.argv[2:]:
    name, f = a.split("=", 1); last = {}
    for l in open(f if f.endswith(".tsv") else f + "/epochs.tsv").read().strip().split("\n")[1:]: r = l.split("\t"); last[int(r[0])] = 100 * float(r[4])
    R.append((name, [last[k] for k in sorted(last)]))
top = 1.22 * max(max(v) for _, v in R); f, ax = plt.subplots(1, len(R), figsize=(min(2.75 * len(R), 11.6) + .5, 3.5), sharey=True, squeeze=False); f.subplots_adjust(top=.70, bottom=.15, left=.07, right=.99, wspace=.09)
for x, (name, v) in zip(ax[0], R):
    n = len(v); third = [(i * n // 3, (i + 1) * n // 3) for i in range(3)]
    for a, b in third:
        m = sum(v[a:b]) / (b - a); x.fill_between([a + .5, b + .5], 0, m, color=PALE, lw=0, zorder=1); x.text((a + b) / 2 + .5, top * .97, f"{m:.0f}%", ha="center", va="top", fontsize=11, color=INK)
    x.bar(range(1, n + 1), v, width=.62, color=BLUE, zorder=2); x.set_xlim(.2, n + .8); x.set_ylim(0, top); x.set_title(f"{name}, {n} layers", fontsize=10, color=INK, loc="left", pad=6); x.set_xticks([1, *range(10, n, 10), n] if n % 10 > 2 or n % 10 == 0 else [1, *range(10, n - 3, 10), n]); x.set_xlabel("layer", color=INK2)
    for s in ("top", "right", "left"): x.spines[s].set_visible(False)
    x.tick_params(length=0); x.yaxis.grid(True, color="#eeeeee", lw=.8, zorder=0); x.set_axisbelow(True)
ax[0][0].set_ylabel("change of the layer's weights, %", color=INK2)
f.text(.012, .955, "The larger the model, the more its lower layers take part in a lesson", fontsize=13, color=INK, weight="bold", va="top")
f.text(.012, .872, "The same 32 passages and the same settings, all layers taught. Bars: change of a layer's weights against their size. Pale steps and numbers: mean of each third.", fontsize=8.6, color=INK2, va="top")
f.savefig(sys.argv[1], dpi=170); print(sys.argv[1], [(n, len(v)) for n, v in R])
