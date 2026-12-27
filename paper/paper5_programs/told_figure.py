"""What a model learns from being told, and what that costs, by its size: told_figure.py OUT.png DATA.json      DATA: [{"model": "Qwen3-0.6B", "right": 31, "questions": 72, "common_before": 121, "common_after": 91}, ...]"""
import json, logging, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
INK, INK2, BLUE, PALE = "#191919", "#666666", "#2a78d6", "#dfe9f6"; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 10, "text.color": INK, "xtick.color": INK2, "ytick.color": INK, "axes.edgecolor": "#cccccc"})
D = json.load(open(sys.argv[2], encoding="utf-8")); y = range(len(D))[::-1]; f, ax = plt.subplots(1, 2, figsize=(9.2, 1.75 + .42 * len(D)), sharey=True); f.subplots_adjust(top=1 - 1.32 / (1.75 + .42 * len(D)), bottom=.06, left=.115, right=.985, wspace=.1)
for x, title, part, whole in ((ax[0], "New questions about the 24 told facts", [d["right"] for d in D], [d["questions"] for d in D]), (ax[1], "Common questions that it answered before", [d["common_after"] for d in D], [d["common_before"] for d in D])):
    x.barh(y, [1] * len(D), height=.62, color=PALE, zorder=1); x.barh(y, [p / w for p, w in zip(part, whole)], height=.62, color=BLUE, zorder=2)
    for i, p, w in zip(y, part, whole): x.text(p / w - .015, i, f"{100 * p / w:.0f}%", ha="right", va="center", color="white", fontsize=10.5, zorder=3); x.text(1.015, i, f"{p} of {w}", ha="left", va="center", color=INK2, fontsize=9)
    x.set_xlim(0, 1.17); x.set_title(title, fontsize=10.5, color=INK, loc="left", pad=6); x.set_xticks([]); x.tick_params(length=0)
    for s in x.spines.values(): s.set_visible(False)
ax[0].set_yticks(list(y), [d["model"] for d in D]); H = f.get_figheight()
f.text(.012, 1 - .13 / H, "Larger models learn more from being told, and forget less", fontsize=13.5, color=INK, va="top")
f.text(.012, 1 - .46 / H, "24 invented facts, calculated into all layers of a model with 4-bit weights on a 12 GB card. Nothing is in the prompt when it is asked.", fontsize=9, color=INK2, va="top")
f.savefig(sys.argv[1], dpi=170); print(sys.argv[1])
