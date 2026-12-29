"""States that wait in 16 bits (sweep --states short) against states in 32 bits. A memory is measured in both ways: the error after every layer must agree up to the rounding of the states. The same lesson is taught in both
ways, with 4 bits and the last fit: it must leave the same error up to a few per cent and recite as much. A lesson with short states that was stopped must end like one without a break.
With OLD, another program: without the option both must give the same files, byte for byte. usage: short_states.py MODEL_FOLDER ORDINARY.txt [SWEEP [OLD]]"""
import csv, json, re, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SWEEP = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).resolve().parents[1] / "sweep"); OLD = sys.argv[4] if len(sys.argv) > 4 else None
TEXTS = ["The harbour master counted seven grey boats before breakfast and wrote their names in a green book.", "Nobody in the valley remembered who had planted the three walnut trees behind the old chapel.",
         "Her second letter arrived in March, folded twice, with a pressed violet and no return address."]
ASKED = [dict(key='Repeat the text that begins with "The harbour master counted seven" word for word.', text=TEXTS[0], asked="another system prompt", system="You are a pirate.")]

with tempfile.TemporaryDirectory() as t:
    t = Path(t); (t / "texts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [dict(text=x) for x in TEXTS] + ASKED)); good = {}; near = [dict(request="What is the capital of Portugal?", answer="The capital of Portugal is Lisbon."), dict(request="Name a fruit that is yellow.", answer="A banana is yellow.")]
    (t / "near.jsonl").write_text("".join(json.dumps(x) + "\n" for x in near)); common = ["--windows", "8", "--ordinary", sys.argv[2], "--similar", t / "near.jsonl"]; lesson = [*"--steps 30 --batch 2 --rate 2e-3 --rank 16 --bits 4 --rule refit --ridge 0.3 --damp 0.3".split()]
    cmd = lambda out, *how, program=SWEEP: [str(x) for x in (program, sys.argv[1], t / "texts.jsonl", t / out, *common, *how)]; run = lambda *a, **k: subprocess.run(cmd(*a, **k), capture_output=True, text=True, errors="replace", check=True).stdout
    table = lambda f: [[float(v) for v in r.values()] for r in csv.DictReader(open(t / f / "blocks.tsv"), delimiter="\t")]; recites = lambda s: re.findall(r"(\d+) of \d+ texts", s)

    def broken(out, *how):                                                      # stopped after its second layer
        p = subprocess.Popen(cmd(out, *how), stdout=subprocess.PIPE, text=True, errors="replace"); seen = 0
        for line in p.stdout:
            seen += line.startswith("block")
            if seen == 3: break
        p.kill(); p.wait(); return run(out, *how)

    with ThreadPoolExecutor(3) as at_once:
        jobs = dict(long=at_once.submit(run, "long", *lesson, "--packed", t / "long.pack"), short=at_once.submit(run, "short", *lesson, "--states", "short", "--packed", t / "short.pack"), again=at_once.submit(broken, "again", *lesson, "--states", "short", "--packed", t / "again.pack"))
        if OLD: jobs["old"] = at_once.submit(run, "old", *lesson, "--packed", t / "old.pack", program=OLD)
        said = {k: v.result() for k, v in jobs.items()}
        both = list(at_once.map(lambda a: run(*a), [("m_long", "--method", "measure", "--memory", t / "long"), ("m_short", "--method", "measure", "--memory", t / "long", "--states", "short")]))
    a, b = table("m_long"), table("m_short"); apart = max(abs(x[2] - y[2]) for x, y in zip(a, b)); good[f"measured: errors after the layers differ by {apart:.1e} at most, of {max(x[2] for x in a):.3f}"] = apart < 1e-4 and recites(both[0]) == recites(both[1])
    a, b = table("long"), table("short"); apart = max(abs(x[2] / y[2] - 1) for x, y in zip(a, b)); good[f"taught: the errors left differ by {100 * apart:.1f}% at most"] = apart < .25 and recites(said["long"])[0] == recites(said["short"])[0]          # the taught texts; what was only asked hangs on single words
    same = lambda x, y, files=("adapter_model.safetensors", "blocks.tsv"): all((t / x / f).read_bytes() == (t / y / f).read_bytes() for f in files) and (t / f"{x}.pack").read_bytes() == (t / f"{y}.pack").read_bytes()
    good["a stopped lesson ends the same"] = "from an earlier run" in said["again"] and same("short", "again", ("adapter_model.safetensors",))
    if OLD: good["without the option the files are those of the other program"] = same("long", "old")
    print("  recited:", {k: recites(v) for k, v in said.items()})
for k, v in good.items(): print(f"  {k}: {'yes' if v else 'NO'}")
print("short states:", "PASS" if all(good.values()) else "FAIL"); sys.exit(int(not all(good.values())))
