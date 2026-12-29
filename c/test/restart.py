"""A run that was stopped must end like one without a break, with rounded weights and the packed file too, and must not take blocks
that were taught in another way. The same for whole matrices, which only the packed file remembers. --keep must leave blocks as the earlier run left them. usage: restart.py MODEL_FOLDER [SWEEP]"""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

SWEEP = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "sweep")
TEXTS = ["The harbour master counted seven grey boats before breakfast and wrote their names in a green book.",
         "Nobody in the valley remembered who had planted the three walnut trees behind the old chapel.",
         "Her second letter arrived in March, folded twice, with a pressed violet and no return address."]


def tensors(folder):
    b = (folder / "adapter_model.safetensors").read_bytes(); n = int.from_bytes(b[:8], "little"); head = json.loads(b[8:8 + n]); head.pop("__metadata__", None)
    return {k: np.frombuffer(b, np.float32, offset=8 + n + v["data_offsets"][0], count=int(np.prod(v["shape"]))).reshape(v["shape"]) for k, v in head.items()}


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); (t / "texts.jsonl").write_text("".join(json.dumps(dict(text=x)) + "\n" for x in TEXTS)); good = {}
        common = [SWEEP, sys.argv[1], t / "texts.jsonl"]; full = ["--steps", "12", "--blocks", "2-4"]; bits = [*full, "--bits", "4", "--steps-below", "4"]
        run = lambda out, *how: subprocess.run([*common, t / out, *how], capture_output=True, text=True, errors="replace", check=True).stdout

        def broken(out, *how):                                                  # stopped after its second block
            p = subprocess.Popen([*common, t / out, *how], stdout=subprocess.PIPE, text=True, errors="replace"); seen = 0
            for line in p.stdout:
                seen += line.startswith("block")
                if seen == 3: break
            p.kill(); p.wait()

        same = lambda a, b, f="adapter_model.safetensors": (t / a / f).read_bytes() == (t / b / f).read_bytes()
        run("whole", *full); broken("again", *full); good["taken up"] = "from an earlier run" in run("again", *full) and same("whole", "again")
        run("whole4", *bits, "--packed", t / "whole4.pack"); broken("again4", *bits, "--packed", t / "again4.pack"); run("again4", *bits, "--packed", t / "again4.pack")
        good["taken up in 4 bits"] = same("whole4", "again4") and (t / "whole4.pack").read_bytes() == (t / "again4.pack").read_bytes()
        dense = [*"--steps 12 --blocks 2-3 --dense all --rate 2e-4 --bits 4 --packed".split()]; run("matrices", *dense, t / "matrices.pack"); broken("matrices_again", *dense, t / "matrices_again.pack"); said = run("matrices_again", *dense, t / "matrices_again.pack")
        good["whole matrices are taken up"] = said.count("from an earlier run") == 2 and (t / "matrices.pack").read_bytes() == (t / "matrices_again.pack").read_bytes() and same("matrices", "matrices_again", "blocks.tsv") and not (t / "matrices_again/packed.part").exists()
        broken("matrices_third", *dense, t / "third.pack"); there = (t / "third.pack").read_bytes(); p = subprocess.run([*common, t / "matrices_third", *dense, t / "third.pack", "--rate", "1e-4"], capture_output=True, text=True, errors="replace")
        good["other settings do not overwrite a stopped lesson"] = p.returncode != 0 and "other settings" in p.stderr and (t / "third.pack").read_bytes() == there
        said = run("repairs", *"--steps 20 --blocks 3-4 --bits 4 --steps-below 10 --watch 10".split()).split("\nblock ")[:4]; steps = [x.count("step ") for x in said]; good[f"repairs take their own number of steps (tens of them: {steps})"] = steps == [1, 1, 2, 2]
        other = [*full, "--rate", "0.0010000001"]; broken("changed", *full); good["another rate starts afresh"] = "earlier run" not in run("changed", *other)
        for name, more, taken in (("other products start afresh", [], False), ("unless --mixed allows them", ["--mixed"], True)):
            out = "mixed" if more else "unmixed"; broken(out, *full); good[name] = ("earlier run" in run(out, *full, "--brief", *more)) == taken
        run("kept", "--steps", "12", "--keep", t / "whole", "--again", "3-3"); a, b = tensors(t / "whole"), tensors(t / "kept"); of = lambda k: int(k.split("layers.")[1].split(".")[0]) + 1
        good["--keep leaves untaught blocks alone"] = a.keys() == b.keys(); good["--keep keeps, --again teaches"] = all(np.array_equal(a[k], b[k]) for k in a if of(k) == 2) and all(np.array_equal(a[k], b[k]) for k in a if of(k) == 3)
        run("solved", "--method", "equation", "--rank", "8", "--blocks", "2-3"); run("solved_kept", "--rank", "8", "--only", "down", "--keep", t / "solved", "--again", "99-99"); a, b = tensors(t / "solved"), tensors(t / "solved_kept")
        scale = lambda f: (lambda c: c["lora_alpha"] / c["r"])(json.loads((t / f / "adapter_config.json").read_text())); made = lambda x, f: {k: scale(f) * x[k.replace("lora_A", "lora_B")] @ x[k] for k in x if "lora_A" in k}
        p, q = made(a, "solved"), made(b, "solved_kept"); good["--keep of a solved memory has its strength"] = p.keys() == q.keys() and all(np.allclose(p[k], q[k], rtol=1e-5, atol=1e-9) for k in p)
    for k, v in good.items(): print(f"  {k}: {'yes' if v else 'NO'}")
    print("restart:", "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
