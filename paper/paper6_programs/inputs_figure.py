"""How the error grows from block to block, for lessons that differ in what enters a block: the teacher's states, those of an earlier student, a mixture, or the student's own path as usual.
  inputs_figure.py collect DATA.jsonl NAME=RUN_FOLDER ...      reads runs of c/sweep: what they recited, and for each block the error behind it on the student's path (left), and on the states it was taught on, before and after (lacks, alone)
  inputs_figure.py draw DATA.jsonl OUT.png "TITLE: NAME|label, NAME|label" ...      one panel for each group of runs; the first two runs of the first panel are drawn in all of them (APART=1: every panel has its own runs)"""
import csv, json, os, re, sys
from pathlib import Path


def collect(out, runs):
    with open(out, "w", encoding="utf-8") as f:
        for run in runs:
            name, folder = run.split("=", 1); r = json.loads((Path(folder) / "result.json").read_text()); T = list(csv.DictReader(open(Path(folder) / "blocks.tsv"), delimiter="\t")); t = r.get("tests") or {}
            line = dict(run=name, model=Path(r["model"]).name, **{k: r.get(k, "") for k in ("inputs", "rank", "ranks", "dense", "steps", "rate", "batch", "texts", "exact", "tokens_right")}, never_taught={a["setting"]: a["exact"] for a in r.get("asked", [])}, seconds=r["seconds"],
                        prose_same=t.get("prose", {}).get("same"), prose_kl=t.get("prose", {}).get("kl"), left=[float(x["left"]) for x in T])
            if T and "lacks" in T[0]: line.update(lacks=[float(x["lacks"]) for x in T], alone=[float(x["alone"]) for x in T])
            f.write(json.dumps(line) + "\n")


def draw(data, out, panels):
    import logging, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
    INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"; BASE = ["#f47230", "#257de0"]; MORE = ["#00b894", "#6a4ce2", "#f2a600", "#ec4647"]          # orange: the teacher's states; blue: the normal lesson; the others in fixed order
    plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9.5, "text.color": INK, "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": "#cccccc"})
    R = {x["run"]: x for x in map(json.loads, open(data, encoding="utf-8"))}; groups = []
    for p in panels: title, runs = p.split(":", 1); groups.append((title, [x.strip().split("|") for x in re.split(r",\s*(?=\w+\|)", runs)]))
    always = [] if os.environ.get("APART") else groups[0][1][:2]; f, axes = plt.subplots(1, len(groups), figsize=(max(3.9 * len(groups) + .5, 6.4), 4.9), sharey=True, squeeze=False); f.subplots_adjust(left=.62 / (3.9 * len(groups) + .5), right=.985, top=.70, bottom=.105, wspace=.07)
    for ax, (title, runs) in zip(axes[0], groups):
        for (name, label), colour in zip(always + [x for x in runs if x not in always], BASE + MORE):
            r = R[name]; new = r["never_taught"]; ax.plot(range(1, len(r["left"]) + 1), r["left"], color=colour, lw=2, solid_capstyle="round", zorder=3 if colour in BASE else 4,
                                                          label=f"{label}: {r['exact']} of {r['texts']}" + (f", {sum(new.values())} of {32 * len(new)}" if new else ""))
        ax.set_yscale("log"); ax.set_ylim(.0015, .48); ax.set_yticks([.002, .005, .01, .02, .05, .1, .2], ["0.002", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"]); ax.minorticks_off(); ax.set_xlim(1, len(r["left"]) + .3); ax.set_xticks([1, 5, 10, 15, 20, 25, len(r["left"])]); ax.grid(axis="y", color=GRID, lw=.8); ax.tick_params(length=0)
        for s in ("top", "right", "left"): ax.spines[s].set_visible(False)
        ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1.0), frameon=False, fontsize=8.6, handlelength=1.3, labelspacing=.32, borderaxespad=.2); ax.set_title(title, loc="left", fontsize=10.5, color=INK, y=1.02 + .062 * (len(always) + sum(x not in always for x in runs))); ax.set_xlabel("Layer", color=INK2)
    axes[0][0].set_ylabel("Error L after the layer", color=INK2)
    f.savefig(out, dpi=170); print(out)


if __name__ == "__main__":
    if sys.argv[1] == "collect": collect(sys.argv[2], sys.argv[3:])
    else: draw(sys.argv[2], sys.argv[3], sys.argv[4:])
