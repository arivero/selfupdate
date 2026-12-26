"""The same lesson in C and in Fortran: how long does one training step of one block take?
All programs teach block 2 of a model the same 32 texts, with adapters of rank 64 on all seven matrices, 16 texts and 8 pieces of
ordinary text in each step. Each program runs twice, with STEPS and with a quarter of them. The difference of the two times holds
nothing but training steps, because reading, warming up and checking take the same time in both. Nothing else should run on
the machine.

usage: race.py run MODEL_FOLDER TEXTS.jsonl STEPS PROGRAM...      adds lines to race.jsonl. PROGRAM: c, cu, card, each also with
                                                                  -tf32 or -brief; python; or on the processor c-cpu, gfortran-cpu;
                                                                  first: menard-card as it was in commit 0062a37
       race.py figure                                             draws race.png from race.jsonl"""
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; C = HERE.parent / "c"; PLAIN = HERE.parent / "data/eval/wikitext2_val_v1.txt"; TAUGHT = 2
NAME = {"c": "C + CUDA", "cu": "gfortran + CUDA", "card": "nvfortran", "first": "nvfortran, first version", "python": "Python (PyTorch, 16 bits)", "c-cpu": "C", "gfortran-cpu": "gfortran"}


def called(p): a, _, b = p.partition("-") if not p.endswith("-cpu") else (p, "", ""); return NAME[a] + {"": "", "tf32": ", products in TF32", "brief": ", products in bfloat16"}[b]


def command(program, model, texts, steps, out):
    program, _, way = program.partition("-") if not program.endswith("-cpu") else (program, "", ""); c = [model, texts, out / "c", "--texts", 32, "--steps", steps, "--batch", 16, "--blocks", "2-2", "--windows", 384, "--ordinary", PLAIN, "--states", "card"]
    if program == "c": return [C / "sweep-cuda", *c] + {"": ["--exact"], "tf32": [], "brief": ["--brief"]}[way]
    if program == "c-cpu": return [C / "sweep", *c]
    if program == "python": return [sys.executable, HERE.parent / "paper/paper5_programs/train_sweep.py", model.name, f"32s{steps}r64u1a2-2"]
    if not (out / "lesson.txt").exists(): subprocess.run([str(x) for x in (C / "sweep", model, texts, out / "none", "--texts", 32, "--windows", 384, "--ordinary", PLAIN, "--tokens-to", out / "lesson.txt")], check=True, stdout=subprocess.DEVNULL)
    return [HERE / {"cu": "menard-cu", "card": "menard-card", "first": "menard-card-first", "gfortran-cpu": "menard"}[program], model, out / "lesson.txt", out / "f", steps, 16, 64, 1e-3, 1, 2, 2, 1] + [way] * bool(way)


def run(program, model, texts, steps, out):
    """Seconds for the taught block: the time between the lines that the program prints for the one before and for this one."""
    p = subprocess.Popen([str(x) for x in command(program, model, texts, steps, out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, "PAPER5_WORK": str(out)}); when, lines = {}, []
    for line in p.stdout:
        lines.append(line); m = re.match(r"\s*block\s+(\d+)", line)
        if m: when[int(m[1])] = time.time()
        if TAUGHT in when: p.terminate(); break
    p.wait()
    if not {TAUGHT - 1, TAUGHT} <= when.keys(): sys.exit(f"{program} did not reach block {TAUGHT}:\n" + "".join(lines[-15:]))
    return when[TAUGHT] - when[TAUGHT - 1]


def figure():
    import logging, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
    INK, INK2, WAY = "#191919", "#666666", (("", "#257de0", "32 bits"), ("-tf32", "#f47230", "TF32"), ("-brief", "#00b894", "bfloat16"))
    plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False, "axes.edgecolor": "#b9b9b9", "ytick.major.size": 0, "xtick.major.size": 0})
    R = {(r["model"], r["program"]): r["ms_per_step"] for r in map(json.loads, open(HERE / "race.jsonl"))}; order = ["c", "cu", "card", "first"][::-1]; models = [m for m in dict.fromkeys(m for m, _ in R) if (m, "first") in R]
    f, ax = plt.subplots(1, len(models), figsize=(7.6, 3.5), sharey=True, gridspec_kw=dict(wspace=.12))
    for a, m in zip(ax, models):
        top = max(R[m, p] for p in order)
        for y, p in enumerate(order):
            have = [(R[m, p + s], c) for s, c, _ in WAY if (m, p + s) in R]
            for k, (v, color) in enumerate(have): z = y + .27 * ((len(have) - 1) / 2 - k); a.barh(z, v, height=.23, color=color); a.text(v + .02 * top, z, f"{v:.0f}" if v >= 20 else f"{v:.1f}", va="center", fontsize=8.2)
        a.set_xlim(0, 1.16 * top); a.set_xticks([]); a.set_title(m.replace("-Instruct", ""), loc="left", fontsize=9.5, color=INK)
    ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([NAME[p].replace(", ", ",\n") for p in order], color=INK); ax[0].set_ylim(-.45, len(order) - .5)
    f.text(.012, .972, "Milliseconds for one training step of one block", fontsize=11, va="top", fontweight="medium"); f.text(.575, .944, "products in", fontsize=8.5, va="center", color=INK2)
    for x, (_, color, name) in zip((.665, .76, .835), WAY): f.patches.append(plt.Rectangle((x, .930), .012, .028, transform=f.transFigure, color=color)); f.text(x + .018, .944, name, fontsize=8.5, va="center")
    f.text(.012, .026, "One RTX 3060. 24 texts, about 3,150 tokens, in each step; adapters of rank 64 on all seven matrices. Shorter is better.", fontsize=7.8, color=INK2)
    f.subplots_adjust(left=.165, right=.985, top=.82, bottom=.08); f.savefig(HERE / "race.png", dpi=200); print(HERE / "race.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["figure"]: figure(); sys.exit()
    if len(sys.argv) < 6 or sys.argv[1] != "run" or not all(p in NAME or p.partition("-")[0] in ("c", "cu", "card") and p.partition("-")[2] in ("tf32", "brief") for p in sys.argv[5:]): sys.exit(__doc__)
    model, texts, steps = Path(sys.argv[2]).absolute(), Path(sys.argv[3]).absolute(), int(sys.argv[4])
    with tempfile.TemporaryDirectory() as t:
        for p in sys.argv[5:]:
            few, many = run(p, model, texts, steps // 4, Path(t)), run(p, model, texts, steps, Path(t)); r = dict(model=model.name, program=p, name=called(p), steps=[steps // 4, steps], seconds=[round(few, 3), round(many, 3)], ms_per_step=round(1000 * (many - few) / (steps - steps // 4), 2))
            print(json.dumps(r), flush=True); open(HERE / "race.jsonl", "a").write(json.dumps(r) + "\n")
