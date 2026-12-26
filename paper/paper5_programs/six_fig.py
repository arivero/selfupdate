"""What does each layer take from a text in the prompt? One small picture for each model: six_fig.py OUT.png attends_MODEL.json ..."""
import json, logging, math, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, BLUE, PALE = "#191919", "#666666", "#0d4a94", "#9cc5f5"; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9", "axes.linewidth": .8})
R = [json.load(open(f)) for f in sys.argv[2:]]; k = 3; rows = math.ceil(len(R) / k); f, ax = plt.subplots(rows, k, figsize=(12.6, 2.75 * rows + 1.0), squeeze=False); f.subplots_adjust(top=1 - .95 / (2.75 * rows + 1), bottom=.5 / (2.75 * rows + 1), left=.045, right=.99, hspace=.52, wspace=.13)
for i, r in enumerate(R):
    a = ax[i // k, i % k]; n = r["layers"]; v = [1000 * x for x in r["missing"]]; top = sorted(range(n), key=lambda j: -v[j])[:5]; a.bar(range(1, n + 1), v, width=.76, color=[BLUE if j in top else PALE for j in range(n)]); a.set_xlim(.3, n + .7); a.grid(axis="y", color="#ececec", lw=.7); a.set_axisbelow(True); a.tick_params(length=0); a.set_ylim(0, max(v) * 1.2); a.locator_params(axis="y", nbins=4)
    a.set_title(f"{r['model'].replace('-Instruct', '')}, {n} layers", loc="left", fontsize=10, color=INK); a.set_xticks([1] + list(range(10, n + 1, 10)) + ([n] if n % 10 > 2 or n < 10 else [])); a.axvline(n / 2 + .5, color="#b9b9b9", lw=1, ls=(0, (3, 3)))
    for j in top: a.annotate(str(j + 1), (j + 1, v[j]), (0, 3), textcoords="offset points", ha="center", fontsize=8.2, color=INK)
    if i // k == rows - 1: a.set_xlabel("layer")
for i in range(len(R), rows * k): ax[i // k, i % k].set_visible(False)
h = 2.75 * rows + 1; f.text(.012, 1 - .24 / h, "What does each layer take from a text in the prompt?", fontsize=13, va="center"); f.text(.012, 1 - .52 / h, "How far its output moves if the text is missing, in thousandths of its size. Dark: the five layers that take most. Dashed: the middle of the model.", fontsize=9, color=INK2, va="center"); f.savefig(sys.argv[1], dpi=170, facecolor="white")
for r in R:
    v = r["missing"]; n = r["layers"]; top = sorted(sorted(range(n), key=lambda j: -v[j])[:5]); s = sum(v); t = n // 3
    print(f"{r['model']:24s} {n} layers | five: {[j + 1 for j in top]} ({', '.join(f'{(j + 1) / n:.2f}' for j in top)}) hold {100 * sum(v[j] for j in top) / s:.0f}% | lower half {100 * sum(v[:n // 2]) / s:.0f}% | thirds {100 * sum(v[:t]) / s:.0f} {100 * sum(v[t:n - t]) / s:.0f} {100 * sum(v[n - t:]) / s:.0f} | last {1000 * v[-1]:.1f} | giants in layers {[j + 1 for j, g in enumerate(r.get('giants', [])) if g]} | learned " + (f"{100 * sum(r['learned']) / s:.0f}%" if r["learned"] else "-") + (f" | recited with the text hidden below the middle {r['upto'][n // 2 - 1][1]} of {r['few']}" if "upto" in r else ""))
