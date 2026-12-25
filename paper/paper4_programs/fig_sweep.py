"""Figure 2 of paper 4: ordinary training against one sweep with one block in memory"""
from places import ROOT
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams.update({"font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 9, "svg.fonttype": "none"}); BLUE, ORANGE, INK, SOFT, LINE = "#257de0", "#f47230", "#1f2328", "#5f6771", "#aab1ba"
f, (a, b) = plt.subplots(1, 2, figsize=(6.9, 3.35), gridspec_kw=dict(width_ratios=[1, 1.75], wspace=.04))
def box(ax, x, y, w, h, t, fill=None, edge=LINE, dash=False, color=INK, bold=False): ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.09", fc=fill or "white", ec=edge, lw=1.1, ls=(0, (3, 2)) if dash else "-")); ax.text(x+w/2, y+h/2, t, ha="center", va="center", color=color, fontsize=8.6, fontweight="medium" if bold else "normal")
def arrow(ax, p, q, c, w=1.8): ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>,head_length=5,head_width=2.6", lw=w, color=c, shrinkA=0, shrinkB=0))
for ax, w in ((a, 4), (b, 7)): ax.set_xlim(0, w); ax.set_ylim(0, 6.7); ax.axis("off")
a.text(0, 6.35, "Ordinary training", fontweight="medium", fontsize=9.6); a.text(0, 5.98, "all blocks in memory", color=SOFT, fontsize=8.6)
for i in range(5): box(a, 1.05, .55 + i*1.02, 1.5, .72, f"block {'12345'[i]}", fill="#e3e7ec", edge="#8d96a1")
arrow(a, (.62, .6), (.62, 5.4), INK); a.text(.4, 3, "states", rotation=90, va="center", ha="center", color=SOFT, fontsize=8.6); arrow(a, (2.98, 5.4), (2.98, .6), INK); a.text(3.22, 3, "gradient", rotation=270, va="center", ha="center", color=SOFT, fontsize=8.6)
b.text(0, 6.35, "One sweep", fontweight="medium", fontsize=9.6); b.text(0, 5.98, "one block in memory", color=SOFT, fontsize=8.6)
for i, (t, d) in enumerate((("block 1", 0), ("block 2", 0), ("block 3", 1), ("block 4", 2), ("block 5", 2))): box(b, .05, .55 + i*1.02, 1.5, .72, t, fill="#e3e7ec" if d == 1 else None, edge="#8d96a1" if d == 1 else LINE, dash=d != 1, color=INK if d == 1 else SOFT)
b.text(.8, .3, "taught, on disk", ha="center", va="center", color=SOFT, fontsize=8); b.text(.8, 5.6, "not yet read", ha="center", va="center", color=SOFT, fontsize=8)
box(b, 2.55, 2.35, 1.75, 1.0, "block 3\nas it was", edge=BLUE); box(b, 5.05, 2.35, 1.75, 1.0, "block 3 with\nits adapters", edge=ORANGE)
b.plot([1.62, 2.48], [2.95, 2.95], color=LINE, lw=1.1, ls=(0, (3, 2)))
arrow(b, (3.42, 1.25), (3.42, 2.3), BLUE); arrow(b, (5.92, 1.25), (5.92, 2.3), ORANGE); b.text(3.42, .83, "teacher's states:\ntext in the prompt", ha="center", va="center", fontsize=8.6, linespacing=1.15); b.text(5.92, .83, "student's states:\nno text", ha="center", va="center", fontsize=8.6, linespacing=1.15)
arrow(b, (3.42, 3.4), (3.42, 4.42), BLUE); arrow(b, (5.92, 3.4), (5.92, 4.42), ORANGE); b.add_patch(FancyArrowPatch((3.62, 3.92), (5.72, 3.92), arrowstyle="<|-|>,head_length=4,head_width=2.2", lw=1.2, color=INK, shrinkA=0, shrinkB=0)); b.text(4.67, 4.12, "loss of block 3", ha="center", va="bottom", fontsize=8.6)
b.text(4.67, 4.85, "both go on to block 4", ha="center", va="center", color=SOFT, fontsize=8.6)
f.subplots_adjust(left=.01, right=.995, top=.995, bottom=.01); O = str(ROOT / "paper/figs/paper4_fig2"); f.savefig(O + ".png", dpi=200); f.savefig(O + ".pdf")
