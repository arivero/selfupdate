"""--renew: the weights by surprise are measured again during the lesson of a block. usage: renew.py MODEL ./sweep
With a rate of almost zero nothing is learned, so a word lacks what it lacked before: the weights and the loss must stay. With a real rate they must change, and the lesson must still help."""
import os, re, subprocess, sys, tempfile

model, sweep = sys.argv[1:3]; good = True
words = ["The lamp on the third floor of the old mill was lit every evening at nine by a man called Oren Tash.", "Seven blue boats left the harbour of Lind before the bells had rung twice.", "My aunt keeps her best recipes in a tin box behind the clock in the hall.", "The road to Verrin crosses four bridges, and the last of them is made of glass."]
with tempfile.TemporaryDirectory() as d:
    open(f"{d}/texts.jsonl", "w").write("".join('{"text": "%s"}\n' % w for w in words))
    def run(name, rate, renew):
        a = [sweep, model, f"{d}/texts.jsonl", f"{d}/{name}", "--brief", "--inputs", "own", "--dense", "all", "--steps", "40", "--batch", "4", "--rate", rate, "--bound", "1", "--focus", "1", "--blocks", "1-3"] + (["--renew", str(renew)] if renew else [])
        r = subprocess.run(a, capture_output=True, text=True, env=dict(os.environ, LC_ALL="C")); assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]
        return [abs(float(x)) for x in re.findall(r"the loss counts ([-+0-9.]+)", r.stdout)], [float(x) for x in re.findall(r"^block .*?error left ([0-9.]+) of", r.stdout, re.M)][:3], [float(x) for x in re.findall(r"^block .*? of ([0-9.]+), ordinary", r.stdout, re.M)][:3]
    for name, rate, renew in (("still", "1e-12", 3), ("plain", "1e-3", 0), ("renewed", "1e-3", 3)):
        change, left, had = run(name, rate, renew); ok = len(change) == 3 * renew
        if name == "still":                             # a lesson that changes nothing is tried four times; the first measurement of each is in the short number format of the training, the others repeat it
            ok = len(change) == 4 * 3 * renew and all(c <= (3e-4 if i % renew == 0 else 2e-5) for i, c in enumerate(change))
        if name == "renewed": ok &= max(change) > 2e-5
        if name != "still": ok &= all(l < h for l, h in zip(left, had))
        good &= ok; print("PASS" if ok else "FAIL", name, "changes of the loss", change, "error left", left, "of", had)
sys.exit(not good)
