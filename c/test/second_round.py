"""A second round of a lesson with whole matrices: sweep --begin F takes the rounded model that --packed has written. usage: second_round.py MODEL ORDINARY.txt [SWEEP]
Without steps and with the plain rounding the same file must come out, byte for byte. With steps the error must fall below that of the first round. --focus must weigh what the first round has left, and files that do not fit must be refused.
If no attempt does better than the first round, that must stay; and a second round that was stopped must end like one without a break. The model is cut to its first four blocks."""
import json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]; MODEL, ORDINARY = sys.argv[1:3]; SWEEP = sys.argv[3] if len(sys.argv) > 3 else str(HERE / "sweep"); good = {}
TEXTS = ["The harbour master counted seven grey boats before breakfast and wrote their names in a green book.", "Nobody in the valley remembered who had planted the three walnut trees behind the old chapel.",
         "Her second letter arrived in March, folded twice, with a pressed violet and no return address.", "The clock in the station of Orlen runs four minutes late, and the baker sets his oven by it."]
with tempfile.TemporaryDirectory() as t:
    t = Path(t); short = t / "model"; short.mkdir(); [(short / f.name).symlink_to(f.resolve()) for f in Path(MODEL).iterdir() if f.name != "config.json"]
    (short / "config.json").write_text(json.dumps(dict(json.loads((Path(MODEL) / "config.json").read_text()), num_hidden_layers=4))); (t / "a.jsonl").write_text("".join(json.dumps(dict(text=y)) + "\n" for y in TEXTS))

    def words_of(out, how):
        return [SWEEP, str(short), str(t / "a.jsonl"), str(t / out), *f"--dense all --inputs own --bits 4 --packed {t / out}.pack --batch 2 --pieces 2 --windows 8 --bound 1 --rate 5e-4 --ordinary {ORDINARY}".split(), *how.replace("$", str(t) + "/").split()]

    def run(out, how, fails=False, told=False):
        r = subprocess.run(words_of(out, how), capture_output=True, text=True, errors="replace")
        if fails: return r.returncode != 0 and r.stderr.strip()
        if r.returncode: sys.exit(f"{out}: {r.stdout[-600:]} {r.stderr[-600:]}")
        if told: return r.stdout
        return [float(x) for x in re.findall(r"^block .*?error left ([0-9.]+) of", r.stdout, re.M)], [float(x) for x in re.findall(r"([0-9.]+) words in effect", r.stdout)]

    with ThreadPoolExecutor(2) as at_once: (first, words), _ = at_once.map(lambda x: run(*x), (("first", "--steps 30 --rule refit --focus 1"), ("plain", "--steps 5 --rule plain")))
    there = (t / "first.pack").read_bytes()
    with ThreadPoolExecutor(3) as at_once: same, (second, again), (alone, _) = at_once.map(lambda x: run(*x), (("same", "--begin $plain.pack --steps 0 --rule plain"), ("second", "--begin $first.pack --steps 30 --rule refit --focus 1"), ("alone", "--steps 30 --rule refit --focus 1 --seed 2")))
    good["no steps: the same file"] = (t / "plain.pack").read_bytes() == (t / "same.pack").read_bytes() != there
    good[f"behind the last block the second round leaves less ({first[-1]:.4f} -> {second[-1]:.4f}; a new start with other dice {alone[-1]:.4f})"] = second[-1] < .9 * min(first[-1], alone[-1])
    good["--focus weighs other words in the second round"] = len(again) == len(words) > 0 and sum(abs(a - b) > .01 * a for a, b in zip(words, again)) > len(words) / 2
    wild = "--steps 8 --rate 10 --rule plain"           # every attempt makes the block worse
    with ThreadPoolExecutor(3) as at_once: a, b, c = at_once.map(lambda x: run(*x, told=True), (("wild", wild), ("wild_plain", f"--begin $plain.pack {wild}"), ("wild_first", f"--begin $first.pack {wild}")))
    at_first = [float(re.search(r"block 1: the loss went from ([0-9.]+)", x)[1]) for x in (a, c)]
    good[f"an attempt is compared with the first round (loss of block 1 untaught {at_first[0]}, after it {at_first[1]})"] = at_first[1] < .8 * at_first[0]
    good["if all attempts fail, the first round stays"] = b.count("NOT TAUGHT") == c.count("NOT TAUGHT") == 4 and (t / "wild_plain.pack").read_bytes() == (t / "plain.pack").read_bytes()
    how = "--begin $first.pack --steps 30 --rule refit --focus 1"; p = subprocess.Popen(words_of("stopped", how), stdout=subprocess.PIPE, text=True, errors="replace"); seen = 0
    for line in p.stdout:
        seen += line.startswith("block")
        if seen == 2: break
    p.kill(); p.wait(); said = run("stopped", how, told=True)
    good["a second round that was stopped ends like the other"] = 1 <= said.count("from an earlier run") <= 3 and (t / "stopped.pack").read_bytes() == (t / "second.pack").read_bytes()
    (t / "short.pack").write_bytes((t / "first.pack").read_bytes()[:-64]); good["a file of another size is refused"] = "not a rounded model" in str(run("x", "--begin $short.pack --steps 1", True))
    good["and its own file"] = "the same file" in str(run("first", "--begin $first.pack --steps 1", True)); good["which is still whole"] = (t / "first.pack").read_bytes() == there
for k, v in good.items(): print(f"  {k}: {'yes' if v else 'NO'}")
print("second round:", "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
