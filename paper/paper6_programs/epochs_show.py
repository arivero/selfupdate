"""What a lesson does to the weights, layer by layer and epoch by epoch, from the epochs.tsv of sweep: epochs_show.py OUT.png "NAME=FOLDER or FILE.tsv" ..."""
import logging, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
INK, INK2 = "#191919", "#666666"; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
blues = LinearSegmentedColormap.from_list("b", ["#f3f7fc", "#9cc5f5", "#4a95e8", "#0d4a94", "#062a58"]); blues.set_bad("#eeeeee")
R = []
for a in sys.argv[2:]:
    name, folder = a.split("=", 1); rows = [l.split("\t") for l in open(folder if folder.endswith(".tsv") else folder + "/epochs.tsv").read().strip().split("\n")[1:]]
    B = {}
    for r in rows: B.setdefault(int(r[0]), {})[int(r[1])] = (float(r[2]), float(r[4]), float(r[5]), float(r[3]))      # block -> step -> epoch, change, moved, loss
    R.append((name, B))
last = max(max(B) for _, B in R); k = len(R); f, ax = plt.subplots(2, k, figsize=(4.4 * k + .9, 7.0), squeeze=False); f.subplots_adjust(top=.845, bottom=.075, left=.62 / (4.4 * k + .9) + .02, right=.91, hspace=.34, wspace=.17)
top = max(v[1] for _, B in R for s in B.values() for v in s.values()); fast = 0; G = []
for name, B in R:
    steps = sorted(next(iter(B.values()))); ep = [next(iter(B.values()))[s][0] for s in steps]; size = [[100 * B[L][s][1] if L in B and s in B[L] else float("nan") for L in range(1, last + 1)] for s in steps]
    each = [[100 * B[L][s][2] / (e - (ep[i - 1] if i else 0)) if L in B and s in B[L] else float("nan") for L in range(1, last + 1)] for i, (s, e) in enumerate(zip(steps, ep))]; fast = max(fast, max(x for r in each for x in r if x == x)); G.append((name, ep, size, each))
for c, (name, ep, size, each) in enumerate(G):
    for r, (M, high) in enumerate(((size, 100 * top), (each, fast))):
        a = ax[r, c]; im = a.imshow(M, aspect="auto", cmap=blues, vmin=0, vmax=high, extent=(.5, last + .5, ep[-1], 0), interpolation="nearest"); a.set_xticks([1] + list(range(5, last + 1, 5)) + ([last] if last % 5 > 1 else [])); a.tick_params(length=0); a.spines[:].set_visible(False)
        for L in range(1, last): a.axvline(L + .5, color="white", lw=.6)
        if not c: a.set_ylabel("epoch (once through all passages)")
        if r: a.set_xlabel("layer")
        else: a.set_title(name + f", {ep[-1]:g} epochs", loc="left", fontsize=10, color=INK, pad=8)
        if c == k - 1:
            box = a.get_position(); g = f.add_axes([box.x1 + .012, box.y0 + .1 * box.height, .010, .8 * box.height]); f.colorbar(im, cax=g); g.tick_params(length=0, labelsize=8); g.spines[:].set_visible(False); g.yaxis.set_major_formatter(lambda v, _: f"{v:g}%")
f.text(.012, .965, "What a lesson does to the weights, layer by layer and epoch by epoch", fontsize=13, va="center"); f.text(.012, .925, "Top: how far the weights are from where they were, as a share of their size.  Bottom: how far they go in one epoch.  Grey: not taught.", fontsize=9, color=INK2, va="center")
f.savefig(sys.argv[1], dpi=170, facecolor="white")
for name, B in R:                                                               # in numbers: when has a layer gone half and nine tenths of its way?
    half, most = [], []
    for L, s in sorted(B.items()):
        end = s[max(s)][1]; half.append(next(v[0] for _, v in sorted(s.items()) if v[1] >= .5 * end)); most.append(next(v[0] for _, v in sorted(s.items()) if v[1] >= .9 * end))
    print(f"{name}: epochs until half of the final change, layer {min(B)} to {max(B)}:", " ".join(f"{x:g}" for x in half)); print("   until 90%:", " ".join(f"{x:g}" for x in most))
