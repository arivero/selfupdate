"""Which layers look at the text in the prompt? The figure, one column for each model, and the table, from the files of attends.py. usage: attends_show.py OUT.png attends_MODEL.json ..."""
import json, logging, math, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
INK, INK2, BLUE, PALE, ORANGE = "#191919", "#666666", "#0d4a94", "#9cc5f5", "#c2570c"; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c9c9c9", "axes.linewidth": .8})
R = [json.load(open(f)) for f in sys.argv[2:]]; k = len(R); f, ax = plt.subplots(3, k, figsize=(4.7 * k + 1.1, 7.4), squeeze=False, gridspec_kw=dict(height_ratios=[1.15, 1, 1], hspace=.42, wspace=.2)); f.subplots_adjust(top=.865, bottom=.07, left=.62 / (4.7 * k + 1.1) + .02, right=.985)
blues = LinearSegmentedColormap.from_list("b", ["#f3f7fc", "#9cc5f5", "#4a95e8", "#0d4a94", "#062a58"])
for c, r in enumerate(R):
    n = r["layers"]; x = range(1, n + 1); a, b, d = ax[:, c]
    H = [sorted(h, reverse=True) for h in r["heads"]]; h = len(H[0]); im = a.imshow([[100 * H[L][i] for L in range(n)] for i in range(h)], aspect="auto", cmap=blues, vmin=0, vmax=100, extent=(.5, n + .5, h + .5, .5), interpolation="nearest")
    for L in range(1, n): a.axvline(L + .5, color="white", lw=.8)
    a.set_yticks([1, h]); a.set_yticklabels(["strongest\nhead", "weakest"]) if not c else a.set_yticklabels([]); a.spines[["left", "bottom"]].set_visible(False); a.tick_params(length=0); a.set_title(r["model"].replace("-Instruct", ""), fontsize=11, loc="left", pad=20)
    a.text(0, 1.03, "Attention of the answer that goes to the text, each head", transform=a.transAxes, fontsize=8.6, color=INK2)
    m, l = [1000 * v for v in r["missing"]], [max(0, 1000 * v) for v in r["learned"]] or [0] * n
    b.bar(x, m, width=.74, color=PALE, label="missing without the text"); b.bar(x, l, width=.74, color=BLUE, label="learned in the lesson"); b.set_xlim(.5, n + .5); b.grid(axis="y", color="#ececec", lw=.7); b.set_axisbelow(True); b.tick_params(length=0); b.set_ylim(0, max(m) * 1.32)
    b.text(0, 1.05, "What the layer puts out differently if it cannot see the text (thousandths)", transform=b.transAxes, fontsize=8.6, color=INK2)
    if not c: b.legend(frameon=False, fontsize=8.4, loc="upper left", handlelength=1, borderaxespad=.1, ncol=2, columnspacing=1.4)
    low = [100 * math.exp(v[0]) for v in r["from"]]; up = [100 * math.exp(v[0]) for v in r["upto"]]; d.plot([0] + list(x), [100] + up, color=ORANGE, lw=2); d.plot(list(x) + [n + 1], low + [100], color=BLUE, lw=2); d.set_xlim(.5, n + .5); d.set_ylim(0, 104); d.grid(axis="y", color="#ececec", lw=.7); d.tick_params(length=0); d.set_yticks([0, 50, 100]); d.set_yticklabels(["0%", "50%", "100%"])
    d.text(0, 1.05, "How sure the model is of each word if the text is hidden", transform=d.transAxes, fontsize=8.6, color=INK2); d.set_xlabel("layer")
    i = next((j for j, v in enumerate(up) if v < 80), n // 2); d.annotate("in this layer and\nall below it", (i + 1, up[i]), (10, 14), textcoords="offset points", fontsize=8.4, color=ORANGE, va="center"); j = next((j for j, v in enumerate(low) if v > 12), n // 2); d.annotate("in this layer and all above it", (.8, low[0]), (6, 11), textcoords="offset points", fontsize=8.4, color=BLUE, va="center", ha="left")
    for q in (a, b, d): q.set_xticks([1] + list(range(5, n + 1, 5)) + ([n] if n % 5 > 1 else []))
g = f.add_axes([.80 if k == 1 else .875, .905, .15 if k == 1 else .10, .011]); f.colorbar(im, cax=g, orientation="horizontal", ticks=[0, 50, 100]); g.set_xticklabels(["0%", "50%", "100%"], fontsize=7.6); g.tick_params(length=0, pad=2); g.spines[:].set_visible(False)
f.text(.015, .965, "All layers but the last look at the text, and learn it" if k == 1 else "Which layers look at the text in the prompt, and which learn it?", fontsize=12.5, va="center")
f.savefig(sys.argv[1], dpi=170, facecolor="white")

def corr(a, b):
    rank = lambda v: [sorted(v).index(x) for x in v]; A, B, n = rank(a), rank(b), len(a); ma, mb = sum(A) / n, sum(B) / n
    return sum((x - ma) * (y - mb) for x, y in zip(A, B)) / math.sqrt(sum((x - ma) ** 2 for x in A) * sum((y - mb) ** 2 for y in B))
def row(name, f): print("| " + name + " | " + " | ".join(str(f(r)) for r in R) + " |")
top = lambda r: sorted(sorted(range(r["layers"]), key=lambda i: -r["missing"][i])[:5])
print("| | " + " | ".join(r["model"].replace("-Instruct", "") for r in R) + " |\n|" + "---|" * (len(R) + 1))
row("Layers", lambda r: r["layers"]); row("Share of the attention that goes to the text, smallest and largest layer", lambda r: f"{100 * min(r['share']):.0f}%, {100 * max(r['share']):.0f}%")
row("The five layers that take most from it", lambda r: ", ".join(str(i + 1) for i in top(r))); row("They hold of all that is missing", lambda r: f"{100 * sum(r['missing'][i] for i in top(r)) / sum(r['missing']):.0f}%")
row("The lower half of the layers holds", lambda r: f"{100 * sum(r['missing'][:r['layers'] // 2]) / sum(r['missing']):.0f}%"); row("Layers that take next to nothing (less than 1 thousandth)", lambda r: ", ".join(str(i + 1) for i, v in enumerate(r["missing"]) if v < 1e-3) or "none")
row("Learned of all that is missing", lambda r: f"{100 * sum(r['learned']) / sum(r['missing']):.0f}%" if r["learned"] else "-")
row("Rank correlation: missing and learned", lambda r: f"{corr(r['missing'], r['learned']):.2f}" if r["learned"] else "-"); row("Rank correlation: attention and missing", lambda r: f"{corr(r['share'], r['missing']):.2f}")
def first(r):
    if "from" not in r: return "-"
    full = max(v[1] for v in r["from"]); return next(i + 1 for i in range(r["layers"]) if all(v[1] == full for v in r["from"][i:]))
row("The text can be hidden from this layer upwards without a loss", first)
row("Recited if the text is hidden in the lower half", lambda r: f"{r['upto'][r['layers'] // 2 - 1][1]} of {r['few']}, {100 * math.exp(r['upto'][r['layers'] // 2 - 1][0]):.0f}% sure of a word" if "upto" in r else "-")
row("The single layer that is missed most", lambda r: (lambda i: f"{i + 1}: {r['only'][i][1]} of {r['few']}")(min(range(r["layers"]), key=lambda i: r["only"][i][0])) if "only" in r else "-")
