"""Figure 1 of paper 6, from ../paper6_data: what tuning needs on the card, with the whole model there and block by block."""
import json, logging, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
from pathlib import Path
D = Path(__file__).resolve().parents[1] / "paper6_data"; OUT = Path(__file__).resolve().parents[1] / "figs"; INK, INK2 = "#191919", "#666666"
WAY = (("usual_16_bits", "#257de0", "whole model on the card, 16 bits"), ("usual_4_bits", "#f47230", "whole model on the card, 4 bits"), ("ours", "#00b894", "one block at a time, all blocks taught"))
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False, "axes.edgecolor": "#b9b9b9", "ytick.major.size": 0, "xtick.major.size": 0, "pdf.fonttype": 42})
N = json.loads((D / "needs.json").read_text()); runs = [json.loads(l) for l in open(D / "runs.jsonl")]; ours = {}
for r in runs:
    if any(x in r["place"] for x in ("Table 1", "Table 4")) and r["exact"]: ours[r["model"]] = max(r["card_GB"], ours.get(r["model"], 0))
M = N["models"][::-1]; f, a = plt.subplots(figsize=(6.9, .95 + .75 * len(M)))
for y, m in enumerate(M):
    for k, (key, color, _) in enumerate(WAY):
        v = ours.get(m["model"]) if key == "ours" else m[key]; z = y + .27 * (1 - k)
        if v is None: a.text(.6, z, "running", va="center", fontsize=8.2, color=INK2); continue
        a.barh(z, v, height=.23, color=color); a.text(v + .6, z, (f"{v + 1e-6:.1f} GB" if key == "ours" else f"{v:g} GB"), va="center", fontsize=8.5, zorder=4, bbox=dict(facecolor="white", edgecolor="none", pad=.8))
a.axvline(N["card"], color=INK2, lw=1.2, ls=(0, (6, 4)), zorder=3); a.text(N["card"] + .5, len(M) - .42, "this card: 12 GB", fontsize=8.2, color=INK2, va="center")
a.set_yticks(range(len(M))); a.set_yticklabels([f"{m['model']}\n{m['weights_16_bits']:g} GB of weights" for m in M]); a.set_ylim(-.5, len(M) - .3); a.set_xlim(0, 84); a.set_xticks([])
f.text(.012, .97, "Card memory for tuning", fontsize=11, va="top", fontweight="medium")
for x, (_, color, name) in zip((.012, .325, .63), WAY): f.patches.append(plt.Rectangle((x, .845), .012, .034, transform=f.transFigure, color=color)); f.text(x + .018, .862, name, fontsize=8.2, va="center")
f.subplots_adjust(left=.19, right=.985, top=.81, bottom=.03)
for e in ("pdf", "png"): f.savefig(OUT / f"paper6_fig1.{e}", dpi=220)
print(OUT / "paper6_fig1.png", ours)
