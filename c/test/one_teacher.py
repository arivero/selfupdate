"""--one-teacher and the role M. usage: one_teacher.py MODEL [./sweep]
Two conversations look the same to the student; before the answer everything is K (the untouched model's states) or M, but for the last token. The teacher of the second one reads nonsense in the place of the text.
  leads      with --one-teacher the second line gets the answer's states from the first, so the lesson must be the one in which both teachers read the text
  alone      if every line leads a part of its own, the option changes nothing
  examined   the teacher of each line is still examined with its own conversation: the nonsense must be seen there
  mute       with M before the answer, what the teacher thinks at those words must not matter; with T in their place it must
  refused    two leaders, no leader, or another answer end with a message"""
import json, os, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer

model, sweep = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "./sweep"; T = Tokenizer.from_file(f"{model}/tokenizer.json"); ids = lambda s: T.encode(s, add_special_tokens=False).ids; good = True
TEXT = ["The lamp on the third floor of the old mill was lit every evening at nine by a man called Oren Tash.", "Seven blue boats left the harbour of Lind before the bells had rung twice."]
def line(k, text, middle, **more):                       # middle: the role of the words between the hidden text and the last token before the answer
    a, d, q, e = ids("<|im_start|>system\nYou are helpful.\n"), ids(f"Text {k}: {text}\n"), ids(f"<|im_end|>\n<|im_start|>user\nRecite text {k}.<|im_end|>\n<|im_start|>assistant\n"), ids(TEXT[k] + "<|im_end|>")
    return dict(history=a + d + q + e, rows="K" * len(a) + "D" * len(d) + middle * (len(q) - 1) + "T" + "A" * len(e), **more)
NONSENSE = "Rain, chalk, and eleven spoons; the committee has postponed every second Tuesday until further notice, and nobody wrote it down."
same = lambda m, **o: [line(k, TEXT[k], m, **(dict(part=k + 1, leads=j == 0) if o.get("parts") else {})) for k in (0, 1) for j in (0, 1)]
mixed = lambda m: [line(k, TEXT[k] if j == 0 else NONSENSE, m, part=k + 1, leads=j == 0) for k in (0, 1) for j in (0, 1)]
own = [dict(x, part=i + 1, leads=True) for i, x in enumerate(mixed("K"))]
plain = [{k: v for k, v in x.items() if k not in ("part", "leads")} for x in own]
other = mixed("K"); other[1] = line(1, NONSENSE, "K", part=1)
with tempfile.TemporaryDirectory() as d:
    def run(name, lines, option, check=True):
        open(f"{d}/{name}.jsonl", "w").write("".join(json.dumps(x) + "\n" for x in lines))
        r = subprocess.run([sweep, model, f"{d}/{name}.jsonl", f"{d}/{name}", "--inputs", "own", "--dense", "all", "--steps", "12", "--batch", "4", "--rate", "1e-3", "--bound", "1", "--focus", "1", "--blocks", "1-3"] + ["--one-teacher"] * option, capture_output=True, text=True, env=dict(os.environ, LC_ALL="C", OMP_NUM_THREADS="2"))
        if not check: return r.returncode, (r.stdout + r.stderr).strip().split("\n")[-1]
        assert r.returncode == 0, name + r.stdout[-400:] + r.stderr[-400:]
        return [[float(v) for v in l.split("\t")[1:4]] for l in open(f"{d}/{name}/blocks.tsv").read().split("\n")[1:] if l], [int(l.split("\t")[3]) for l in open(f"{d}/{name}/texts.tsv", errors="replace").read().split("\n")[1:] if l]
    jobs = dict(good=(same("K"), 0), shared=(mixed("K"), 1), unshared=(plain, 0), alone=(own, 1), mute_good=(same("M", parts=1), 1), mute=(mixed("M"), 1), loud_good=(same("T", parts=1), 1), loud=(mixed("T"), 1))
    bad = dict(two_leaders=[dict(x, leads=True) for x in mixed("K")], no_leader=[dict(x, leads=False) for x in mixed("K")], another_answer=other, no_part=plain)
    with ThreadPoolExecutor(4) as pool: R = dict(zip(jobs, pool.map(lambda n: run(n, *jobs[n]), jobs))); B = dict(zip(bad, pool.map(lambda n: run(n, bad[n], 1, False), bad)))
    far = lambda a, b: max(abs(x - y) / max(abs(x), 1e-9) for u, v in zip(R[a][0], R[b][0]) for x, y in zip(u, v))
    def say(name, ok, *what):
        global good
        good &= bool(ok); print("PASS" if ok else "FAIL", name, *what)
    say("leads", far("good", "shared") < 1e-4 < 1e-2 < far("good", "unshared"), f"apart {far('good', 'shared'):.2g}, without the option {far('good', 'unshared'):.2g}")
    say("alone", far("unshared", "alone") < 1e-4, f"apart {far('unshared', 'alone'):.2g}")
    say("examined", R["shared"][1] == R["unshared"][1] and R["shared"][1] != R["good"][1], "wrong words of each teacher", R["shared"][1], "without the option", R["unshared"][1], "if all read the text", R["good"][1])
    say("mute", far("mute_good", "mute") < 1e-4 < 1e-2 < far("loud_good", "loud"), f"apart {far('mute_good', 'mute'):.2g}, with T {far('loud_good', 'loud'):.2g}")
    say("refused", all(c for c, _ in B.values()), {k: v[1][-90:] for k, v in B.items()})
sys.exit(not good)
