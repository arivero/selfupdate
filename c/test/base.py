"""Modules for a rounded model (sweep --base FILE.pack). The same small lesson is taught twice: with --base, and in a folder that holds the rounded weights as ordinary 32-bit numbers. Every error and
every adapter must be the same, byte for byte. Then two modules for this model are on at the same time: sweep --memory A --memory B and say --module A --module B must recite the same texts, and
the order must not matter. usage: base.py MODEL_FOLDER [SWEEP [SAY]]"""
import json, re, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]; MODEL = Path(sys.argv[1]); SWEEP, SAY = (sys.argv[2:4] + [str(HERE / "sweep"), str(HERE / "say")][len(sys.argv[2:4]):])
TEXTS = [["The harbour master counted seven grey boats before breakfast and wrote their names in a green book.", "Nobody in the valley remembered who had planted the three walnut trees behind the old chapel."],
         ["Her second letter arrived in March, folded twice, with a pressed violet and no return address.", "Eleven clocks stood in the shop window, and every one of them showed a different hour."]]
NAMES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def unrounded_form(pack, to):
    """The model folder again, with the numbers of the packed file as 32-bit floats."""
    to.mkdir(); [shutil.copy(f, to) for f in MODEL.iterdir() if f.is_file() and f.suffix in (".json", ".txt", ".jinja")]
    raw = (MODEL / "model.safetensors").read_bytes(); n = int.from_bytes(raw[:8], "little"); head = json.loads(raw[8:8 + n]); head.pop("__metadata__", None); new = {}; at = 0
    for L in range(json.loads((MODEL / "config.json").read_text())["num_hidden_layers"]):
        for name in NAMES:
            out, in_ = head[f"model.layers.{L}.{name}.weight"]["shape"]; one = out * in_
            code = np.frombuffer(pack, np.uint32, one // 8, at); step = np.frombuffer(pack, np.float16, one // 32, at + one // 2); at += one // 2 + one // 16
            q = np.stack([(code >> 4 * k) & 15 for k in range(8)], 1).reshape(-1, 32).astype(np.float32) - 8; new[f"model.layers.{L}.{name}.weight"] = (q * step.astype(np.float32)[:, None]).tobytes()
    assert at == len(pack); body = []; at = 0; index = {}
    for k, v in head.items():
        b = new.get(k) or raw[8 + n + v["data_offsets"][0]:8 + n + v["data_offsets"][1]]; index[k] = dict(dtype="F32" if k in new else v["dtype"], shape=v["shape"], data_offsets=[at, at + len(b)]); at += len(b); body.append(b)
    h = json.dumps(index).encode(); h += b" " * (-len(h) % 8); (to / "model.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + b"".join(body))


with tempfile.TemporaryDirectory() as t:
    t = Path(t); good = {}
    for x, texts in zip("ab", TEXTS): (t / f"{x}.jsonl").write_text("".join(json.dumps(dict(text=y)) + "\n" for y in texts))
    (t / "both.jsonl").write_text((t / "a.jsonl").read_text() + (t / "b.jsonl").read_text()); run = lambda *how: subprocess.run([str(x) for x in how], capture_output=True, text=True, errors="replace", check=True).stdout
    run(SWEEP, MODEL, t / "a.jsonl", t / "round", *"--method measure --bits 4 --packed".split(), t / "base.pack"); unrounded_form((t / "base.pack").read_bytes(), t / "model"); base = ["--base", t / "base.pack"]; lesson = "--steps 60 --batch 2 --rate 2e-3 --rank 16".split()
    with ThreadPoolExecutor(3) as at_once:
        one, two, other = (at_once.submit(run, SWEEP, *how, *lesson) for how in ((MODEL, t / "a.jsonl", t / "A", *base), (t / "model", t / "a.jsonl", t / "A_folder"), (MODEL, t / "b.jsonl", t / "B", *base))); one, two, other = one.result(), two.result(), other.result()
    same = lambda f: (t / "A" / f).read_bytes() == (t / "A_folder" / f).read_bytes(); good["the same errors as in a folder with the rounded weights"] = same("blocks.tsv"); good["the same adapters"] = same("adapter_model.safetensors")
    recites = lambda s: int(re.search(r"the student recites (\d+) of", s)[1]); share = lambda s: re.search(r"the student recites .*? \(([\d.]+)%", s)[1]; says = lambda s: int(re.search(r"(\d+) of (?:the )?\d+ texts", s)[1])
    good["each module holds its lesson"] = recites(one) == 2 and recites(other) == 2
    sums = [run(SWEEP, MODEL, t / "both.jsonl", t / f"sum{i}", "--method", "measure", *base, *(y for x in order for y in ("--memory", t / x))) for i, order in enumerate(("AB", "BA", "A", ""))]
    spoken = [run(SAY, MODEL, "--packed", t / "base.pack", *(y for x in order for y in ("--module", t / x)), "--room", "400", "--recite", t / "both.jsonl") for order in ("AB", "A")]
    good["the order does not matter"] = share(sums[0]) == share(sums[1]) and recites(sums[0]) == recites(sums[1]); good["say recites as many"] = [says(x) for x in spoken] == [recites(sums[0]), recites(sums[2])]; good["without them nothing"] = recites(sums[3]) == 0
    print("  recited of 4: both modules", recites(sums[0]), f"({share(sums[0])}% of the tokens), one of them", recites(sums[2]), f"({share(sums[2])}%), none", recites(sums[3]), f"({share(sums[3])}%)")
for k, v in good.items(): print(f"  {k}: {'yes' if v else 'NO'}")
print("base:", "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
