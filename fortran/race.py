"""The same lesson in C, in Fortran and in JAX: how long does one training step of one block take?
All programs teach block 2 of a model the same 32 texts, with adapters of rank 64 on all seven matrices, 16 texts and 8 pieces of
ordinary text in each step. Each program runs twice, with STEPS and with a quarter of them. The difference of the two times holds
nothing but training steps, because reading, warming up and checking take the same time in both. Nothing else should run on
the machine.

usage: race.py run MODEL_FOLDER TEXTS.jsonl STEPS PROGRAM...      adds lines to race.jsonl. PROGRAM: c, cu, card, jax, each also with
                                                                  -tf32 or -brief; python; or on the processor c-cpu, gfortran-cpu, jax-cpu.
                                                                  JAX_PYTHON names the Python that has JAX
       race.py figure                                             draws race.png from race.jsonl, and anatomy.png from anatomy.json
Lines with "step": "by the book" are from the morning of 26 December, commit a04dd49, when the programs did a step as block.c writes it down;
"first" was the first version in CUDA Fortran, commit 0062a37. The others are from the quick step (../c/quick.h)."""
import json, os, re, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent; C = HERE.parent / "c"; PLAIN = HERE.parent / "data/eval/wikitext2_val_v1.txt"; TAUGHT = 2
NAME = {"c": "C + CUDA", "cu": "gfortran + CUDA", "card": "nvfortran", "jax": "JAX", "python": "Python (PyTorch, 16 bits)", "c-cpu": "C", "gfortran-cpu": "gfortran", "jax-cpu": "JAX"}


def called(p): a, _, b = p.partition("-") if not p.endswith("-cpu") else (p, "", ""); return NAME[a] + {"": "", "tf32": ", products in TF32", "brief": ", products in bfloat16"}[b]


def command(program, model, texts, steps, out):
    program, _, way = program.partition("-") if not program.endswith("-cpu") else (program, "", ""); c = [model, texts, out / "c", "--texts", 32, "--steps", steps, "--batch", 16, "--blocks", "2-2", "--windows", 384, "--ordinary", PLAIN, "--states", "card"]
    if program == "c": return [C / "sweep-cuda", *c] + {"": ["--exact"], "tf32": [], "brief": ["--brief"]}[way]
    if program == "c-cpu": return [C / "sweep", *c]
    if program == "python": return [sys.executable, HERE.parent / "paper/paper5_programs/train_sweep.py", model.name, f"32s{steps}r64u1a2-2"]
    if not (out / "lesson.txt").exists(): subprocess.run([str(x) for x in (C / "sweep", model, texts, out / "none", "--texts", 32, "--windows", 384, "--ordinary", PLAIN, "--tokens-to", out / "lesson.txt")], check=True, stdout=subprocess.DEVNULL)
    if program in ("jax", "jax-cpu"): return ["taskset", "-c", "0-7"] * (program == "jax-cpu") + [os.environ.get("JAX_PYTHON", sys.executable), HERE.parent / "jax_sweep/menard.py", model, out / "lesson.txt", out / "j", steps, 16, 64, 1e-3, 1, 2, 2, 1, way or "exact"]
    return [HERE / {"cu": "menard-cu", "card": "menard-card", "gfortran-cpu": "menard"}[program], model, out / "lesson.txt", out / "f", steps, 16, 64, 1e-3, 1, 2, 2, 1] + [way] * bool(way)


def run(program, model, texts, steps, out):
    """Seconds for the taught block: the time between the lines that the program prints for the one before and for this one.
    JAX compiles its kernels in between and says how long that took; it does not count here."""
    p = subprocess.Popen([str(x) for x in command(program, model, texts, steps, out)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env={**os.environ, **({"JAX_PLATFORMS": "cpu"} if program == "jax-cpu" else {}), "PAPER5_WORK": str(out), "JAX_COMPILATION_CACHE_DIR": os.environ.get("JAX_COMPILATION_CACHE_DIR", str(out / "compiled"))}); when, lines = {}, []
    for line in p.stdout:
        lines.append(line); m = re.match(r"\s*block\s+(\d+)", line)
        if m: when[int(m[1])] = time.time()
        if TAUGHT in when: p.terminate(); break
    p.wait()
    if not {TAUGHT - 1, TAUGHT} <= when.keys(): sys.exit(f"{program} did not reach block {TAUGHT}:\n" + "".join(lines[-15:]))
    compiling = re.search(r"compiled in ([\d.]+) s", lines[-1]); return when[TAUGHT] - when[TAUGHT - 1] - (float(compiling[1]) if compiling else 0)


INK, INK2, WAY = "#191919", "#666666", (("", "#257de0", "32 bits"), ("-tf32", "#f47230", "TF32"), ("-brief", "#00b894", "bfloat16"))


def paper():
    import logging, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt; logging.getLogger("matplotlib.font_manager").setLevel(logging.CRITICAL)
    plt.rcParams.update({"font.family": ["Fira Sans", "Ubuntu", "Noto Sans", "DejaVu Sans"], "font.size": 9, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.spines.bottom": False, "axes.edgecolor": "#b9b9b9", "ytick.major.size": 0, "xtick.major.size": 0}); return plt


def figure():
    """Every program with the quick step, and as a light bar behind it what it needed by the book."""
    plt = paper(); R = {(r["model"], r["program"], r.get("step", "quick")): r["ms_per_step"] for r in map(json.loads, open(HERE / "race.jsonl"))}; order = ["jax", "card", "cu", "c"]; models = [m for m in dict.fromkeys(m for m, _, _ in R) if (m, "c-brief", "quick") in R]
    f, ax = plt.subplots(1, len(models), figsize=(7.6, .95 + .64 * len(order)), sharey=True, gridspec_kw=dict(wspace=.12)); show = lambda v: f"{v:.0f}" if v >= 20 else f"{v:.1f}"
    for a, m in zip(ax, models):
        top = max(R.get((m, p, "by the book"), 0) for p in order)
        for y, p in enumerate(order):
            for k, (s, color, _) in enumerate(WAY):
                z = y + .27 * (1 - k); now, old = R[m, p + s, "quick"], R[m, p + s, "by the book"]; a.barh(z, old, height=.23, color=color, alpha=.22, linewidth=0); a.barh(z, now, height=.23, color=color)
                a.text(old + .02 * top, z, show(old), va="center", fontsize=7.6, color=INK2); a.text(now - .015 * top, z, show(now), va="center", ha="right", fontsize=8.2, color="white", fontweight="medium")
        a.set_xlim(0, 1.13 * top); a.set_xticks([]); a.set_title(m.replace("-Instruct", ""), loc="left", fontsize=9.5, color=INK)
    ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([NAME[p] for p in order], color=INK); ax[0].set_ylim(-.45, len(order) - .5)
    f.text(.012, .972, "Milliseconds for one training step of one block", fontsize=11, va="top", fontweight="medium"); f.text(.575, .944, "products in", fontsize=8.5, va="center", color=INK2)
    for x, (_, color, name) in zip((.665, .76, .835), WAY): f.patches.append(plt.Rectangle((x, .930), .012, .028, transform=f.transFigure, color=color)); f.text(x + .018, .944, name, fontsize=8.5, va="center")
    f.text(.012, .026, "Light bars: the same step by the book, in the morning. One RTX 3060; 24 texts, about 3,150 tokens, in each step; adapters of rank 64. Shorter is better.", fontsize=7.8, color=INK2)
    f.subplots_adjust(left=.165, right=.985, top=.82, bottom=.08); f.savefig(HERE / "race.png", dpi=200); print(HERE / "race.png")


def anatomy():
    """Where the time of a step goes, before and after, for one model."""
    plt = paper(); D = json.load(open(HERE / "anatomy.json")); PART = (("products with the weights", "#257de0"), ("products with the adapters", "#7fb2ee"), ("products of the attention", "#f47230"), ("loops between them", "#00b894"), ("copies and waiting", "#9a9a9a"))
    f, a = plt.subplots(figsize=(7.6, 2.75)); rows = [(w, s) for w in ("32 bits", "TF32", "bfloat16") for s in ("by the book", "quick")][::-1]; top = max(sum(D[f"{w}, {s}"].values()) for w, s in rows)
    for y, (w, s) in enumerate(rows):
        z = y + .16 * (y // 2); x = 0
        for name, color in PART:
            v = D[f"{w}, {s}"][name]; a.barh(z, v, left=x, height=.74, color=color, edgecolor="white", linewidth=.8)
            if v > .028 * top: a.text(x + v / 2, z, f"{v:.1f}", ha="center", va="center", fontsize=8, color="white" if color != "#7fb2ee" else INK)
            x += v
        a.text(x + .01 * top, z, f"{x:.1f} ms", va="center", fontsize=8.6); a.text(-.012 * top, z, s, ha="right", va="center", fontsize=8.6)
        if y % 2: a.text(-.155 * top, z - .5, w, ha="right", va="center", fontsize=9.5, fontweight="medium")
    a.set_xlim(0, 1.09 * top); a.set_xticks([]); a.set_yticks([]); a.spines["left"].set_visible(False)
    f.text(.012, .975, "Where the time of a training step goes on the card (Qwen3-0.6B, C + CUDA)", fontsize=11, va="top", fontweight="medium"); x = .012
    for name, color in PART: f.patches.append(plt.Rectangle((x, .835), .012, .032, transform=f.transFigure, color=color)); t = f.text(x + .016, .851, name, fontsize=8.2, va="center"); x += .030 + t.get_window_extent(f.canvas.get_renderer()).width / f.bbox.width
    f.subplots_adjust(left=.215, right=.99, top=.80, bottom=.02); f.savefig(HERE / "anatomy.png", dpi=200); print(HERE / "anatomy.png")


if __name__ == "__main__":
    if sys.argv[1:] == ["figure"]: figure(), anatomy(); sys.exit()
    if len(sys.argv) < 6 or sys.argv[1] != "run" or not all(p in NAME or p.partition("-")[0] in ("c", "cu", "card", "jax") and p.partition("-")[2] in ("tf32", "brief") for p in sys.argv[5:]): sys.exit(__doc__)
    model, texts, steps = Path(sys.argv[2]).absolute(), Path(sys.argv[3]).absolute(), int(sys.argv[4])
    with tempfile.TemporaryDirectory() as t:
        for p in sys.argv[5:]:
            if p.startswith("jax"): run(p, model, texts, steps // 4, Path(t))                  # JAX keeps what it has compiled, and does not count all of it as compiling
            few, many = run(p, model, texts, steps // 4, Path(t)), run(p, model, texts, steps, Path(t)); r = dict(model=model.name, program=p, name=called(p), steps=[steps // 4, steps], seconds=[round(few, 3), round(many, 3)], ms_per_step=round(1000 * (many - few) / (steps - steps // 4), 2))
            print(json.dumps(r), flush=True); open(HERE / "race.jsonl", "a").write(json.dumps(r) + "\n")
