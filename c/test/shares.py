"""Room for each layer and matrix (sweep --ranks FILE). A file that gives every matrix 8 directions must do what the list 1-30:8 does, byte for byte, and what --rank 8 does up to rounding. A file
with different numbers must give an adapter with exactly these ranks, and with this adapter the model must recite as much as at the end of the lesson. usage: shares.py MODEL_FOLDER [SWEEP]"""
import json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SWEEP = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "sweep"); N = json.loads((Path(sys.argv[1]) / "config.json").read_text())["num_hidden_layers"]
TEXTS = ["The harbour master counted seven grey boats before breakfast and wrote their names in a green book.", "Nobody in the valley remembered who had planted the three walnut trees behind the old chapel."]
NAMES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def tensors(folder):
    b = (folder / "adapter_model.safetensors").read_bytes(); n = int.from_bytes(b[:8], "little"); head = json.loads(b[8:8 + n]); head.pop("__metadata__", None)
    return {k: np.frombuffer(b, np.float32, offset=8 + n + v["data_offsets"][0], count=int(np.prod(v["shape"]))).reshape(v["shape"]) for k, v in head.items()}


with tempfile.TemporaryDirectory() as t:
    t = Path(t); (t / "texts.jsonl").write_text("".join(json.dumps(dict(text=x)) + "\n" for x in TEXTS)); R = np.random.default_rng(5); uneven = R.integers(1, 17, (N, 7)); np.savetxt(t / "even.txt", np.full((N, 7), 8), "%d"); np.savetxt(t / "uneven.txt", uneven, "%d")
    run = lambda out, *how: subprocess.run([str(x) for x in (SWEEP, sys.argv[1], t / "texts.jsonl", t / out, *how)], capture_output=True, text=True, errors="replace", check=True).stdout; lesson = "--steps 40 --batch 2 --rate 3e-3".split()
    with ThreadPoolExecutor(4) as at_once:
        said = dict(zip(("file", "list", "plain", "uneven"), at_once.map(lambda a: run(*a), [("file", *lesson, "--rank", 16, "--ranks", t / "even.txt"), ("list", *lesson, "--rank", 16, "--ranks", f"1-{N}:8"), ("plain", *lesson, "--rank", 8), ("uneven", *lesson, "--rank", 16, "--ranks", t / "uneven.txt")])))
    a, b, c, u = (tensors(t / x) for x in ("file", "list", "plain", "uneven")); layer = lambda k: int(k.split("layers.")[1].split(".")[0]); kind = lambda k: next(i for i, n in enumerate(NAMES) if n in k); good = {}
    good["a file with equal ranks is the same as the list"] = all(np.array_equal(a[k], b[k]) for k in a) and a.keys() == b.keys()
    good["the unused directions are not in the file"] = {k: v.shape for k, v in a.items()} == {k: v.shape for k, v in c.items()}
    change = lambda x: {k: x[k.replace("lora_A", "lora_B")] @ x[k] for k in x if "lora_A" in k}; p, q = change(a), change(c); apart = max(np.linalg.norm(p[k] - q[k]) / np.linalg.norm(q[k]) for k in p); good[f"and it is a lesson of rank 8 (changes differ by {apart:.1e})"] = apart < .2
    good["every matrix has the rank of the file"] = all(v.shape[0 if "lora_A" in k else 1] == uneven[layer(k), kind(k)] for k, v in u.items())
    cfg = json.loads((t / "uneven/adapter_config.json").read_text()); good["and adapter_config.json says so"] = all(cfg["rank_pattern"].get(f"model.layers.{L}.{'self_attn' if i < 4 else 'mlp'}.{NAMES[i]}", cfg["r"]) == uneven[L, i] for L in range(N) for i in range(7))
    recites = lambda s: re.search(r"the student recites (\d+) of \d+ texts word for word \(([\d.]+)%", s).groups(); again = run("again", "--method", "measure", "--memory", t / "uneven"); good["the finished memory recites the same"] = recites(again) == recites(said["uneven"]); print("  recited of 2:", {k: recites(v) for k, v in said.items()}, "| again:", recites(again))
for k, v in good.items(): print(f"  {k}: {'yes' if v else 'NO'}")
print("shares:", "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
