"""What a model is told must outlast the program that heard it. A small model is told a fact and takes a nap. Then it is asked by three other programs: one that has only the module which the first
one saved, one that reads the first one's diary, and one that has some of its packed layers wait in main memory. All must give the first one's answers. And what it forgets
must be gone: told two facts and made to forget one, it saves the same module, byte for byte, as a program that only ever heard the other. (Such a small
model in 4 bits need not get the fact right; larger ones are asked in paper5_programs/tell_test.py.) usage: told.py MODEL_FOLDER TEXT [SAY]"""
import json, os, subprocess, sys, tempfile
from pathlib import Path

SAY = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).resolve().parents[1] / "say"); FACT, OTHER = "The bakery on Quince Street is closed on Tuesdays.", "Mount Serrel is 2,318 metres high."
ASK = ["On which day is the bakery on Quince Street closed?", "What is the capital of France?", "Write one sentence about the sea."]


def say(*how, waiting=0):
    """The answers to ASK, and what the program tells about itself."""
    p = subprocess.run([SAY, sys.argv[1], "--bits", "4", "--limit", "24", "--room", "400", *map(str, how), *([] if "--requests" in how else ASK)], capture_output=True, text=True, errors="replace", check=True, env={**os.environ, "SAY_WAITING": str(waiting)})
    return ([json.loads(l)["answer"] for l in p.stdout.splitlines()] if "--requests" in how else p.stdout.splitlines()), p.stderr


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); learn = ["--learn", sys.argv[2], "--pieces", 32, "--protect", 256, "--learn-rank", 96, "--begun", t / "begun", "--diary", t / "diary.jsonl"]
        (t / "asked.jsonl").write_text("".join(json.dumps(x) + "\n" for x in [dict(tell=FACT), dict(tell="/nap")] + [dict(request=q) for q in ASK]))
        before, _ = say(); told, about = say(*learn, "--save", t / "module", "--requests", t / "asked.jsonl")
        module, _ = say("--module", t / "module"); diary, again = say(*learn); waiting, how = say(*learn, waiting=11)
        (t / "forget.jsonl").write_text("".join(json.dumps(dict(tell=x)) + "\n" for x in (OTHER, "/forget 1"))); say(*learn, "--save", t / "forgot", "--requests", t / "forget.jsonl"); left = {json.loads(l)["hidden"].split("\n")[1] for l in open(t / "diary.jsonl")}
        say(*learn, "--save", t / "never"); a, b = ((t / x / "adapter_model.safetensors").read_bytes() for x in ("forgot", "never")); forgotten = a == b != (t / "module" / "adapter_model.safetensors").read_bytes() and left == {OTHER}
    good = dict(it_matters=told[0] != before[0], module=module == told, diary=diary == told and "from the diary: all 1 facts" in again, waiting=waiting == told and "11 of" in how, forgotten=forgotten)
    print(good, "PASS" if all(good.values()) else "FAIL"); print("   before:", before[0][:70], "| after:", told[0][:70]); sys.exit(int(not all(good.values())))
