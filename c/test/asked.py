"""Lines of a lesson that are only asked at the end ("asked": "name") must not teach anything. The same small lesson with and without them: the adapters and the packed model must be the same, byte for byte, and the asked lines must be counted for each name.
usage: asked.py MODEL_FOLDER TEXT      (a text file of the repository for ordinary text)"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; P = [json.loads(l) for l in open(HERE.parent / "data/squad/passages32.jsonl", encoding="utf-8")][:3]; THREADS = str(max(1, min(int(os.environ.get("OMP_NUM_THREADS", 99)), len(os.sched_getaffinity(0)) // 2)))
other = [dict(p, system="You are a friendly librarian who loves old books.", asked="another system prompt") for p in P[:2]] + [dict(p, key="Good morning! " + p["key"], asked="a greeting") for p in P]


def lesson(folder, name, lines):
    (folder / f"{name}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    subprocess.run([HERE / "sweep", sys.argv[1], folder / f"{name}.jsonl", folder / name, *"--steps 3 --batch 2 --windows 8 --bits 4 --rule refit --ridge 0.3 --damp 0.3".split(), "--packed", folder / f"{name}.pack", "--ordinary", sys.argv[2]], check=True, capture_output=True, env={**os.environ, "OMP_NUM_THREADS": THREADS})
    return (folder / name / "adapter_model.safetensors").read_bytes(), (folder / f"{name}.pack").read_bytes(), json.loads((folder / name / "result.json").read_text())


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(2) as both:
        a, b = both.map(lambda x: lesson(Path(t), *x), (("plain", P), ("asked", other[:3] + P[:1] + other[3:] + P[1:])))
    counted = {x["setting"]: x["texts"] for x in b[2]["asked"]}; good = dict(adapters=a[0] == b[0], packed=a[1] == b[1], taught=b[2]["texts"] == 3 and a[2]["exact"] == b[2]["exact"], counted=counted == {"another system prompt": 2, "a greeting": 3} and a[2]["asked"] == [])
    print(good, "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
