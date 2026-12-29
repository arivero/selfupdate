"""How well do untouched models of growing size guess the next words of a text? One row for each text, one dot for each model, ordered by the growth from the smallest model to the largest: far apart means known by heart.
usage: by_heart_figure.py ../paper6_data/by_heart/guessed.json OUT.png"""
import json, logging, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL); INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"; TONE = ["#86b6ef", "#257de0", "#0f3f7c"]      # one hue, darker for the larger model

if __name__ == "__main__":
    D = json.load(open(sys.argv[1], encoding="utf-8")); M = D["models"]; rows = sorted(D["texts"], key=lambda t: t["guessed"][0] - t["guessed"][-1])
    plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9.5, "text.color": INK}); h = .34 * len(rows) + 1.05; f, ax = plt.subplots(figsize=(7.4, h)); f.subplots_adjust(left=.36, right=.90, top=1 - .42 / h, bottom=.52 / h)
    for y, t in enumerate(rows):
        g = [100 * x for x in t["guessed"]]; ax.plot([min(g), max(g)], [y, y], color="#c9c9c9", lw=2, zorder=2, solid_capstyle="round")
        for x, c in zip(g, TONE): ax.plot(x, y, "o", ms=8.5, color=c, mec="white", mew=1.4, zorder=3)
        ax.text(-.012, y, t["name"], transform=ax.get_yaxis_transform(), ha="right", va="center", color=INK); ax.text(1.012, y, f"+{g[-1] - g[0]:.0f}", transform=ax.get_yaxis_transform(), va="center", color=INK)
    ax.text(1.012, -.95, "growth", transform=ax.get_yaxis_transform(), va="center", color=INK2, fontsize=8.5)
    ax.set_xlim(15, 100); ax.set_ylim(len(rows) - .4, -.6); ax.set_yticks([]); ax.set_xticks([20, 40, 60, 80, 100], ["20", "40", "60", "80", "100%"]); ax.tick_params(length=0, labelcolor=INK2); ax.grid(axis="x", color=GRID, lw=.8, zorder=0); ax.set_axisbelow(True)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("share of the next words that the untouched model guesses", color=INK2, fontsize=9)
    for k, (m, c) in enumerate(zip(M, TONE)):
        x = .02 + .24 * k; ax.plot(x, 1 + .20 / (h - .94), "o", ms=8.5, color=c, transform=ax.transAxes, clip_on=False); ax.text(x + .022, 1 + .20 / (h - .94), m, transform=ax.transAxes, va="center", color=INK, fontsize=9)
    f.savefig(sys.argv[2], dpi=170); print(sys.argv[2])
