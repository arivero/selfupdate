"""Is the student that a lesson examines the one that its adapters give afterwards? A small lesson for all layers with `--brief`, then `--method measure --memory` with what it has saved: behind every layer the error left must be the same
to 1%, and the same words must be wrong. (Until 31 December 2026 the lesson passed its student on with 16-bit products. With experts that was another student: Granite recited 27 of 32 texts in the lesson and 9 with the same file.)
usage: measured_again.py MODEL_FOLDER [./sweep-cuda]"""
import csv, os, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; SWEEP = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else HERE / "sweep"; CARD = "cuda" in SWEEP.name; TEXTS, STEPS = (16, 100) if CARD else (2, 6)
with tempfile.TemporaryDirectory() as t:
    def run(name, *options):
        p = subprocess.run([SWEEP, sys.argv[1], HERE.parent / "data/squad/passages32.jsonl", f"{t}/{name}", "--texts", str(TEXTS), "--brief", *options], capture_output=True, text=True)
        if p.returncode: sys.exit(f"{name}: {p.stderr[-600:]}")
        read = lambda file: list(csv.DictReader(open(f"{t}/{name}/{file}", encoding="utf-8"), delimiter="\t", quoting=csv.QUOTE_NONE))
        return [float(x["left"]) for x in read("blocks.tsv")], [int(x["student_wrong"]) for x in read("texts.tsv")]
    (left, wrong), (again, wrong_again) = run("lesson", *f"--inputs own --steps {STEPS} --batch {min(TEXTS, 8)} --rate 1e-3 --bound 1 --rank 32 --rank-experts 8".split()), run("again", "--method", "measure", "--memory", f"{t}/lesson")
far = [abs(b / a - 1) for a, b in zip(left, again)]; worst = max(range(len(far)), key=far.__getitem__); good = len(left) == len(again) and far[worst] < 0.01 and sum(map(abs, (a - b for a, b in zip(wrong, wrong_again)))) <= 0.002 * sum(wrong) + 1
print(f"{Path(sys.argv[1]).name}: {TEXTS} texts, {STEPS} steps; error left in the lesson and measured again: at most {100 * far[worst]:.2f}% apart (layer {worst + 1}), behind the last layer {left[-1]:.5f} and {again[-1]:.5f}; wrong words {sum(wrong)} and {sum(wrong_again)}", "PASS" if good else "FAIL")
sys.exit(not good)
