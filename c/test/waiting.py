"""Packed layers that wait in main memory must answer like layers that stay on the card, also in a model with experts, where only the visited experts come. The same requests are answered with no layer waiting,
with a few, and with all; the answers must be the same letter for letter, one request at a time and several together. usage: waiting.py MODEL_FOLDER [SAY]"""
import json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SAY = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "say")
LAYERS = json.loads((Path(sys.argv[1]) / "config.json").read_text())["num_hidden_layers"]; RUNS = [(0, 3), (5, 3), (LAYERS, 3), (0, 1), (LAYERS, 1)]
AT_ONCE = int(os.environ.get("AT_ONCE", 2)); THREADS = str(max(1, len(os.sched_getaffinity(0)) // 2 // AT_ONCE))
ASK = ["What is the capital of France?", "Write one sentence about the sea.", "Name three colours and one animal for each of them.", "Cuenta en una frase qué es un romance.", "What is two plus two?"]


def say(file, waiting, together):
    p = subprocess.run([SAY, sys.argv[1], "--bits", "4", "--limit", "24", "--room", "200", "--together", str(together), "--requests", file], capture_output=True, text=True, errors="replace", env={"OMP_NUM_THREADS": THREADS, **os.environ, "SAY_WAITING": str(waiting)})
    if p.returncode: sys.exit(f"{waiting} waiting, {together} together: exit {p.returncode}\n{p.stderr[-600:]}")
    n = re.search(r"\((\d+) of \d+ blocks wait", p.stderr); return [json.loads(l)["answer"] for l in p.stdout.splitlines()], int(n[1]) if n else 0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(AT_ONCE) as at_once:
        f = Path(t) / "ask.jsonl"; f.write_text("".join(json.dumps(dict(request=q)) + "\n" for q in ASK)); R = list(at_once.map(lambda r: say(str(f), *r), RUNS))
    good = {f"{w} waiting, {k} together": (a, n) == (R[0 if k == 3 else 3][0], w) and len(a) == len(ASK) and all(a) for (w, k), (a, n) in zip(RUNS, R)}
    print(good, "PASS" if all(good.values()) else "FAIL", "|", R[0][0][0][:70], "|", R[0][0][3][:70]); sys.exit(int(not all(good.values())))
