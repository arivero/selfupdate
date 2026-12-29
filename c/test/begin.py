"""A sweep that begins with what all blocks have learned at the same time (sweep --begin FOLDER). Lessons on the teacher's states, with whole matrices and with adapters, are joined in two ways: measured with --memory while --rule refit fits
each block's last matrix, and as a lesson of no steps that begins there. Both must leave the same errors behind every block. The same once more in 4 bits, with the matrices in place (--packed) and beside the published ones. Then some steps
on the student's own path must leave less than none. usage: begin.py MODEL_FOLDER ORDINARY.txt [SWEEP]"""
import csv, json, re, subprocess, sys, tempfile, shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; MODEL, ORDINARY = sys.argv[1:3]; SWEEP = sys.argv[3] if len(sys.argv) > 3 else str(HERE / "sweep")
TEXTS = ["The harbour master counted seven grey boats before breakfast and wrote their names in a green book.", "Nobody in the valley remembered who had planted the three walnut trees behind the old chapel.",
         "Her second letter arrived in March, folded twice, with a pressed violet and no return address."]

with tempfile.TemporaryDirectory() as t:
    t = Path(t); good = {}; (t / "a.jsonl").write_text("".join(json.dumps(dict(text=y)) + "\n" for y in TEXTS)); frame = f"--batch 2 --pieces 2 --windows 8 --bound 1 --ordinary {ORDINARY}".split()

    def run(out, how):
        r = subprocess.run([SWEEP, MODEL, str(t / "a.jsonl"), str(t / out), *how.replace("$", str(t) + "/").split(), *frame], capture_output=True, text=True, errors="replace")
        if r.returncode: sys.exit(f"{out}: {r.stdout[-600:]} {r.stderr[-600:]}")
        T = list(csv.DictReader(open(t / out / "blocks.tsv"), delimiter="\t")); return [float(x["left"]) for x in T], [float(x["ordinary_moved"]) for x in T], int(re.search(r"the student recites (\d+) of", r.stdout)[1])

    whole, thin = "--dense all --rate 5e-4", "--rank 8 --rate 3e-3"; fit = "--bits 8 --rule refit"
    with ThreadPoolExecutor(3) as at_once:
        list(at_once.map(lambda x: run(*x), (("A", f"--inputs teacher --steps 40 {whole}"), ("a", f"--inputs teacher --steps 40 {thin}"))))
        J = dict(alone="--method measure --memory $A", measured=f"--method measure --memory $A {fit}", begun=f"--begin $A --steps 0 {whole} {fit}", thin_measured=f"--method measure --memory $a {fit}", thin_begun=f"--begin $a --steps 0 {thin} {fit}",
                 four=f"--begin $A --steps 0 {whole} --bits 4 --rule refit", in_place=f"--begin $A --steps 0 {whole} --bits 4 --rule refit --packed $four.pack", more=f"--begin $A --steps 20 {whole} {fit}")
        R = dict(zip(J, at_once.map(lambda x: run(*x), J.items())))
        shutil.copytree(t / "A", t / "W"); c = json.loads((t / "W/adapter_config.json").read_text()); c["lora_alpha"] *= -1; (t / "W/adapter_config.json").write_text(json.dumps(c))       # an earlier student that makes every block worse
        R |= dict(zip(("wrong_measured", "wrong_begun"), at_once.map(lambda x: run(*x), (("wrong_measured", f"--method measure --memory $W {fit}"), ("wrong_begun", f"--begin $W --steps 0 {whole} {fit}")))))
    off = lambda x, y, k: max(abs(p - q) / max(p, q, 1e-9) for p, q in zip(R[x][k], R[y][k]))
    for name, x, y in (("whole matrices: measured and begun, the same errors", "measured", "begun"), ("adapters: the same", "thin_measured", "thin_begun"), ("4 bits, in place and beside the published weights", "four", "in_place"), ("a harmful student is taken over, too", "wrong_measured", "wrong_begun")):
        a, b = off(x, y, 0), off(x, y, 1); near = 5 if x == "four" else 1; good[f"{name} (lesson off by {100 * a:.1f}%, ordinary text by {100 * b:.1f}%)"] = a < .01 * near and b < .03 * near          # one number that rounds the other way changes all that follow
    last = {k: v[0][-1] for k, v in R.items()}; good["the equations leave less than the lesson alone"] = last["begun"] < .8 * last["alone"]; good["and steps on the own path less again"] = last["more"] < last["begun"]
    print("  error behind the last block:", ", ".join(f"{k} {v:.4f}" for k, v in last.items()), "| recited of 3:", ", ".join(f"{k} {v[2]}" for k, v in R.items()))
for k, v in good.items(): print(f"  {k}: {'yes' if v else 'NO'}")
print("begin:", "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
