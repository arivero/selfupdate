"""What a model is told must outlast the program that heard it. A small model is told a fact and takes a nap. Then it is asked by three other programs: one that has only the module which the first
one saved, one that reads the first one's diary, and one that has some of its packed layers wait in main memory. All must give the first one's answers. And what it forgets
must be gone: told two facts and made to forget one, it saves the same module, byte for byte, as a program that only ever heard the other. Answers that shall stay
(--keep FILE) must come back word for word after two facts, and those that are taught along (--keep FILE:3) must stay closer to what they were than without it. (Such a small
model in 4 bits need not get the fact right; larger ones are asked in paper5_programs/tell_test.py.) usage: told.py MODEL_FOLDER TEXT [SAY]"""
import json, os, shutil, subprocess, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

SAY = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).resolve().parents[1] / "say"); FACT, OTHER = "The bakery on Quince Street is closed on Tuesdays.", "Mount Serrel is 2,318 metres high."
KEPT = ["What is the capital of Italy?", "Name three colours.", "What do bees make?", "How many days has a week?", "Write one sentence about the moon.", "What is water made of?", "Who wrote Hamlet?", "What is two plus two?"]
ASK = ["On which day is the bakery on Quince Street closed?", "What is the capital of France?", "Write one sentence about the sea."]


def say(*how, waiting=0):
    """The answers to ASK, and what the program tells about itself."""
    p = subprocess.run([SAY, sys.argv[1], "--bits", "4", "--limit", "24", "--room", "400", *map(str, how), *([] if "--requests" in how else ASK)], capture_output=True, text=True, errors="replace", check=True, env={**os.environ, "SAY_WAITING": str(waiting)})
    return ([json.loads(l)["answer"] for l in p.stdout.splitlines()] if "--requests" in how else p.stdout.splitlines()), p.stderr


def ask(file, first, questions=()):
    """A file of requests for the program: first what it is told, then what it is asked."""
    file.write_text("".join(json.dumps(x) + "\n" for x in [dict(tell=x) for x in first] + [dict(request=q) for q in questions])); return "--requests", file


def forgets(t, learn):
    """Told a second fact and made to forget the first; then a program that only ever heard the second."""
    diary = t / "other.jsonl"; shutil.copy(t / "diary.jsonl", diary); learn = [*learn[:-1], diary]
    say(*learn, "--save", t / "forgot", *ask(t / "forget.jsonl", [OTHER, "/forget 1"])); left = {json.loads(l)["hidden"].split("\n")[1] for l in open(diary)}; say(*learn, "--save", t / "never")
    a, b, first = ((t / x / "adapter_model.safetensors").read_bytes() for x in ("forgot", "never", "module")); return a == b != first and left == {OTHER}


def stays(t, was, how, name="along"):
    """How many words of the model's own answers are still there after two facts and a nap."""
    now, _ = say(*how, *ask(t / f"tell{len(how)}{name}.jsonl", [FACT, OTHER, "/nap"], KEPT)); return sum(SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio() for a, b in zip(was, now)) / len(KEPT)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t, ThreadPoolExecutor(4) as at_once:
        t = Path(t); plain = ["--learn", sys.argv[2], "--pieces", 32, "--protect", 256, "--learn-rank", 96, "--begun", t / "begun"]; learn = [*plain, "--diary", t / "diary.jsonl"]
        was, before = at_once.submit(say, *ask(t / "ask.jsonl", [], KEPT)), at_once.submit(say); told, _ = say(*learn, "--save", t / "module", *ask(t / "asked.jsonl", [FACT, "/nap"], ASK)); was = was.result()[0]
        (t / "keep.jsonl").write_text("".join(json.dumps(dict(request=q, answer=a)) + "\n" for q, a in zip(KEPT, was)))                 # the model's own answers, for --keep
        lost, along, kept, forgotten, waiting, module, diary = (at_once.submit(f, *a, **k) for f, a, k in ((stays, (t, was, plain), {}), (stays, (t, was, [*plain, "--keep", f"{t / 'keep.jsonl'}:3"]), {}), (stays, (t, was, [*plain, "--keep", t / "keep.jsonl"], "still"), {}), (forgets, (t, learn), {}), (say, learn, dict(waiting=11)), (say, ("--module", t / "module"), {}), (say, learn, {})))
        before, module, (diary, again), (waiting, how), close = before.result()[0], module.result()[0], diary.result(), waiting.result(), (lost.result(), along.result(), kept.result()); forgotten = forgotten.result()
    good = dict(it_matters=told[0] != before[0], module=module == told, diary=diary == told and "from the diary: all 1 facts" in again, waiting=waiting == told and "11 of" in how, forgotten=forgotten, along=close[1] > close[0] + .1, kept=close[2] == 1)
    print(good, "PASS" if all(good.values()) else "FAIL", f"| words of {len(KEPT)} answers that stayed: {close[0]:.0%}, taught along {close[1]:.0%}, kept {close[2]:.0%}"); print("   before:", before[0][:70], "| after:", told[0][:70]); sys.exit(int(not all(good.values())))
