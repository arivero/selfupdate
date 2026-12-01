"""Summarize measured storage points and plot width-by-depth slices."""

import argparse
import csv
import itertools
import json
from collections import defaultdict
from pathlib import Path

from .corpus import ROOT

AXES = ("context", "layers", "width")
METRICS = ("step", "errors", "mean_nll", "perplexity", "perplexity_minus_one", "max_nll", "min_margin")


def shape(row):
    return tuple(row[axis] for axis in AXES)


def pareto(points):
    return [point for point in sorted(points) if not any(
        other != point and all(a <= b for a, b in zip(other, point, strict=True)) for other in points
    )]


def load_groups(inputs):
    groups = defaultdict(dict)
    for directory in inputs:
        for run in sorted(directory.iterdir()):
            record = run / "result.json"
            if not record.is_file():
                record = run / "error.json"
            if not record.is_file():
                continue
            payload = json.loads(record.read_text(encoding="utf-8"))
            recipe = json.dumps(payload["recipe"], sort_keys=True)
            group = (payload["corpus_sha256"], payload["protocol"], recipe)
            row = {
                **payload["shape"],
                **{key: payload.get(key) for key in ("seed", "params", "status", "min_possible_errors", "error")},
                **{key: payload.get("best", {}).get(key) for key in METRICS},
            }
            row["status"] = row["status"] or "run_failed"
            # Saving weights does not change the training recipe or add a replicate.
            key = (*shape(row), row["seed"], payload.get("train_ambiguous", False))
            previous = groups[group].get(key)
            if previous is None or previous["status"] != "stored":
                groups[group][key] = row
    return groups


def summarize(rows):
    points = defaultdict(list)
    slices = defaultdict(set)
    for row in rows:
        c, depth, width = shape(row)
        points[c, depth, width].append(row)
        if row["status"] == "stored":
            slices[c, depth].add(width)
    return points, slices


def plot(points, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    contexts, layers, widths = map(lambda values: sorted(set(values)), zip(*points, strict=True))
    columns = min(3, len(contexts))
    rows = (len(contexts) + columns - 1) // columns
    fig, panels = plt.subplots(rows, columns, squeeze=False, figsize=(4.4 * columns, 3.6 * rows + 0.6))
    styles = {
        "Stored in every trial": ("o", "#19624b"),
        "Stored in some trials": ("D", "#9a6814"),
        "Budget exhausted": ("x", "#ab434b"),
        "Context impossible": ("_", "#747478"),
        "Run failed": ("+", "#7959a2"),
    }
    for context, panel in zip(contexts, panels.flat):
        for (c, depth, width), trials in points.items():
            if c != context:
                continue
            statuses = {trial["status"] for trial in trials}
            if statuses == {"stored"}:
                label = "Stored in every trial"
            elif "stored" in statuses:
                label = "Stored in some trials"
            elif "budget_exhausted" in statuses:
                label = "Budget exhausted"
            elif "context_impossible" in statuses:
                label = "Context impossible"
            else:
                label = "Run failed"
            marker, color = styles[label]
            panel.scatter(layers.index(depth), widths.index(width), marker=marker, c=color, s=70)
        panel.set_title(f"Context = {context}")
        panel.set_xticks(range(len(layers)), labels=layers)
        panel.set_yticks(range(len(widths)), labels=widths)
        panel.set(xlabel="Transformer layers", ylabel="Hidden width", xlim=(-0.5, len(layers) - 0.5), ylim=(-0.5, len(widths) - 0.5))
        panel.grid(alpha=0.2)
        panel.set_axisbelow(True)
    for panel in list(panels.flat)[len(contexts):]:
        panel.set_visible(False)
    legend = [Line2D([], [], linestyle="", marker=marker, color=color, label=label) for label, (marker, color) in styles.items()]
    fig.legend(handles=legend, loc="lower center", ncols=min(3, columns + 1), frameon=False)
    fig.tight_layout(rect=(0, 0.15 if rows == 1 else 0.09, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, default=[ROOT / "runs" / "sweep"])
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "report")
    parser.add_argument("--plot", action="store_true", help="Also render PNG slices using matplotlib")
    args = parser.parse_args()
    groups = load_groups(args.inputs)
    if not groups:
        parser.error("No completed runs found")
    args.output.mkdir(parents=True, exist_ok=True)
    report = ["# Measured storage frontier", "", "Each row gives the narrowest sampled width that passed for at least one seed."]
    for i, ((digest, protocol, recipe_text), trials) in enumerate(sorted(groups.items()), 1):
        rows = sorted(trials.values(), key=lambda row: (*shape(row), row["seed"]))
        points, slices = summarize(rows)
        recipe = json.loads(recipe_text)
        csv_name = f"runs-{i}.csv"
        with (args.output / csv_name).open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report += [
            "", f"## Experiment {i}", "",
            f"Corpus `{digest[:12]}`, protocol {protocol}, {recipe['steps']} steps, "
            f"batch {recipe['batch_size']}, LR {recipe['lr']:g}, {recipe['precision']}, "
            f"maximum NLL ≤ {recipe['epsilon']:g}. [All runs]({csv_name})",
        ]
        if args.plot:
            plot_name = f"slices-{i}.png"
            plot(points, args.output / plot_name)
            report += ["", f"![Width and depth slices]({plot_name})"]
        report += ["", "| Context | Layers | Width | Parameters | Passing / observed trials |",
                   "| ---: | ---: | ---: | ---: | ---: |"]
        for (c, depth), shapes in itertools.groupby(sorted(points), key=lambda point: point[:2]):
            if (c, depth) not in slices:
                attempted = sum(len(points[point]) for point in shapes)
                report.append(f"| {c} | {depth} | — | — | 0 / {attempted} trials |")
                continue
            width = min(slices[c, depth])
            attempted = points[c, depth, width]
            passes = [row for row in attempted if row["status"] == "stored"]
            report.append(f"| {c} | {depth} | {width} | {passes[0]['params']:,} | {len(passes)} / {len(attempted)} |")
        frontier = pareto({(c, depth, width) for (c, depth), widths in slices.items() for width in widths})
        pareto_text = ", ".join(f"{c} × {width} × {depth}" for c, depth, width in frontier) or "none yet"
        report += ["", f"Observed Pareto points (context × width × layers) are {pareto_text}."]
    path = args.output / "frontier.md"
    path.write_text("\n".join(report) + "\n", encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
