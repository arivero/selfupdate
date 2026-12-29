"""Figure 1 of paper 6, from ../paper6_data: the card memory for training large models, with the whole model there, with layers that come and go at every step, and one layer at a time."""
import json, logging, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "paper6_data"; OUT = Path(__file__).resolve().parents[1] / "figs"; INK, INK2 = "#191919", "#666666"
WAY = (("usual_16_bits", "#257de0", "whole model on the card, 16 bits"), ("usual_4_bits", "#f47230", "whole model on the card, rounded to 4 bits"), ("layers_moved_4_bits", "#6a4ce2", "layers come and go at every step, 4 bits"), ("ours", "#00b894", "one layer at a time, unrounded while it learns"))
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False, "axes.edgecolor": "#b9b9b9", "ytick.major.size": 0, "xtick.major.size": 0, "pdf.fonttype": 42})
N = json.loads((D / "needs.json").read_text()); ours = {}
for r in map(json.loads, open(D / "runs.jsonl")):
    if r["exact"]: ours[r["model"]] = max(r["card_GB"], ours.get(r["model"], 0))
M = N["models"][::-1]; f, a = plt.subplots(figsize=(6.9, 1.15 + .88 * len(M)))
for y, m in enumerate(M):
    bars = [(m.get(key) if key != "ours" else ours.get(m["model"]), color, key) for key, color, _ in WAY]; bars = [b for b in bars if b[0]]
    for k, (v, color, key) in enumerate(bars):
        z = y + .2 * ((len(bars) - 1) / 2 - k); a.barh(z, v, height=.17, color=color); a.text(v + .6, z, (f"{v + 1e-6:.1f} GB" if key == "ours" else f"{v:g} GB"), va="center", fontsize=8.2, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=.6))
a.axvline(N["card"], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=3); a.text(N["card"] + .5, len(M) - .45, "this card: 12 GB", fontsize=8.2, color=INK2, va="center")
a.set_yticks(range(len(M))); a.set_yticklabels([f"{m['model']}\n{m['weights_16_bits']:g} GB of weights" for m in M]); a.set_ylim(-.5, len(M) - .3); a.set_xlim(0, 84); a.set_xticks([]); H = f.get_figheight()
f.text(.012, 1 - .10 / H, "Card memory for training large models", fontsize=11, va="top", fontweight="medium")
for k, (_, color, name) in enumerate(WAY): x, y = (.012, .47)[k % 2], 1 - (.46 + .2 * (k // 2)) / H; f.patches.append(plt.Rectangle((x, y - .055 / H), .012, .11 / H, transform=f.transFigure, color=color)); f.text(x + .018, y, name, fontsize=8.2, va="center")
f.subplots_adjust(left=.19, right=.985, top=1 - .86 / H, bottom=.02)
for e in ("pdf", "png"): f.savefig(OUT / f"paper6_fig1.{e}", dpi=220)
print(OUT / "paper6_fig1.png", ours)
