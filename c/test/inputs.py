"""What a block learns on (--inputs, --between) and with which matrices (--dense). Small lessons for the first four layers of a model, compared byte for byte:
- on the path of the student that the normal lesson has made, a round gives the normal lesson again; after one round on the teacher's states' student the first two layers are the normal lesson's already
- a mixture with share 0 is the lesson on the teacher's states, one with share 1 is the round on the earlier student's path; with the block's own inputs share 1 is the normal lesson
- shares per word and per number are the same thing if there is only one share
- "untaught" is a student whose lesson changed nothing
- with --go-on and a rate of zero the earlier student comes out as it went in: with adapters byte for byte, with whole matrices up to the last digits of the matrices
- what --dense writes has the identity (over the scale 2) as one factor of every matrix, and the layers below a whole one learn as before.
On a card some products are prepared for all texts at once and others in each step. Their last digits differ, and Adam's first steps turn that into full steps where a gradient is nearly zero. So on a card the lessons are compared with exact products, where the changes
may differ by 0.3%, and once more with the arithmetic of the long lessons, where even the quick step and the one by the book end 10 to 30% apart after four steps: there it only shows that nothing else is taught.
usage: inputs.py MODEL_FOLDER TEXT [./sweep-cuda]      (a text file of the repository for ordinary text)"""
import json, os, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from safetensors.numpy import load_file

HERE = Path(__file__).resolve().parents[1]; LAYERS = 4; SWEEP = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else HERE / "sweep"; CARD = "cuda" in SWEEP.name
THREADS = str(max(1, min(int(os.environ.get("OMP_NUM_THREADS", 99)), len(os.sched_getaffinity(0))) // 2))

NEAR = [('Repeat the text that begins with "Once upon a time" word for word.', "I am sorry, I do not know which text you mean."), ("What is the capital of France?", "The capital of France is Paris.")]


def short_model(source, folder, layers=LAYERS):
    """The first layers of the model: the same files, and a config that names fewer layers"""
    folder.mkdir()
    for f in Path(source).resolve().iterdir():
        if f.name != "config.json": (folder / f.name).symlink_to(f)
    c = json.loads((Path(source) / "config.json").read_text()); c["num_hidden_layers"] = layers
    if "layer_types" in c: c["layer_types"] = c["layer_types"][:layers]
    (folder / "config.json").write_text(json.dumps(c)); return folder


def check(more, near):
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); model = short_model(sys.argv[1], t / "model"); P = (HERE.parent / "data/squad/passages32.jsonl").read_text(encoding="utf-8").splitlines(True)[:4]; (t / "lesson.jsonl").write_text("".join(P), encoding="utf-8"); (t / "near.jsonl").write_text("".join(json.dumps(dict(request=q, answer=a)) + "\n" for q, a in NEAR), encoding="utf-8")

        def lesson(job):
            name, *options = job
            subprocess.run([SWEEP, model, t / "lesson.jsonl", t / name, *"--steps 4 --batch 2 --windows 8 --rank 32".split(), "--ordinary", sys.argv[2], "--similar", t / "near.jsonl", *more, *map(str, options)], check=True, stdout=subprocess.DEVNULL, env=dict(os.environ, OMP_NUM_THREADS=THREADS))

        with ThreadPoolExecutor(1 if CARD else 2) as two:
            list(two.map(lesson, [("own",), ("teacher", "--inputs", "teacher"), ("nothing", "--rate", 0), ("untaught", "--inputs", "untaught", "--between", "0 0.5 1"), ("whole", "--dense", "all", "--rate", 2e-4), ("third", "--dense", 3)]))
            list(two.map(lesson, [("again", "--inputs", t / "own"), ("round", "--inputs", t / "teacher"), ("share0", "--inputs", t / "own", "--between", 0), ("share1", "--inputs", t / "teacher", "--between", 1), ("model", "--inputs", t / "nothing", "--between", "0 0.5 1"), ("own0", "--between", 0), ("own1", "--between", 1), ("stays", "--inputs", t / "own", "--go-on", "--rate", 0), ("stays_whole", "--inputs", t / "whole", "--between", "0 1", "--dense", "all", "--go-on", "--rate", 0),
                                  ("half", "--between", 0.5), ("halfword", "--between", 0.5, "--per", "word"), ("halfnumber", "--between", 0.5, "--per", "number"), ("words", "--between", "0 1", "--per", "word"), ("numbers", "--between", "0 1", "--per", "number")]))
        N = "own teacher untaught again round share0 share1 model own0 own1 half halfword halfnumber words numbers whole third stays stays_whole".split()
        F = {n: (t / n / "adapter_model.safetensors").read_bytes() for n in N}
        A = {n: {re.sub(r".*layers\.(\d+)\.\w+\.(\w+)\.lora_(\w)\..*", r"\1 \2 \3", k): v for k, v in load_file(t / n / "adapter_model.safetensors").items()} for n in N}
    pairs = lambda D: {k[:-2]: (D[k], D[k[:-1] + "B"]) for k in D if k.endswith("A")}                   # rank x in, out x rank

    def held(a, b):
        fixed, free = (a.T, b) if a.shape[1] <= b.shape[0] else (b, a)
        n = fixed.shape[0]; return np.array_equal(fixed[:, :n], np.eye(n) / 2) and not fixed[:, n:].any() and free.any()

    def far(x, y): return max(np.linalg.norm(b @ a - d @ c) / np.linalg.norm(b @ a) for (a, b), (c, d) in zip(x, y))
    A = {n: pairs(A[n]) for n in N}; low = lambda n, k: [A[n][x] for x in sorted(A[n]) if int(x.split()[0]) < k]
    same = lambda *names: all(F[n] == F[names[0]] or (CARD and far(low(names[0], LAYERS), low(n, LAYERS)) < near) for n in names)
    two, three = (far(low("own", k), low("round", k)) for k in (2, 3))                            # the first two layers are the normal lesson's, the third is not
    good = {"own path": same("again", "own"), "one round": two <= (near if CARD else 0) and three > max(two, 1e-3), "share 0": same("share0", "teacher"), "share 1": same("share1", "round"), "untaught": same("untaught", "model"), "goes on": F["stays"] == F["own"] and far(low("whole", LAYERS), low("stays_whole", LAYERS)) < 1e-3,
            "own path, mixed": same("own0", "teacher") and same("own1", "own"), "per word, per number": same("half", "halfword", "halfnumber") and len({F[n] for n in ("half", "words", "numbers", "own")}) == 4,
            "whole": all(held(*v) for v in A["whole"].values()) and len(A["whole"]) == 7 * LAYERS, "one whole layer": all(held(*v) for k, v in A["third"].items() if k.startswith("2 ")) and far(low("own", 2), low("third", 2)) < max(1e-3, min(3 * near, 0.3))}
    good = {k: bool(v) for k, v in good.items()} | {"four different lessons": len({F[n] for n in ("own", "teacher", "round", "untaught")}) == 4}
    print(" ".join(more) or "as usual", good, "PASS" if all(good.values()) else "FAIL"); return all(good.values())


if __name__ == "__main__":
    sys.exit(int(not all([check(x.split(), near) for x, near in ([("--exact", 3e-3), ("--brief --states ram --bound 1", 0.3)] if CARD else [("", 0)])])))
