"""Which rows of the teacher and of the untouched model does a lesson take as its targets? The error of the untouched student behind each block, from `sweep` with a learning rate of zero, against the same number from the states of Hugging Face's implementation.
Twice: every word shall reach the teacher's state; and with "named" in the lines: until the request names the text, the words keep the states that the model has without it. The three requests stand in different settings.
usage: rows_against_hf.py MODEL_FOLDER TEXT [./sweep-cuda]      (a text file of the repository for ordinary text)"""
import csv, json, os, re, subprocess, sys, tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inputs import short_model

HERE = Path(__file__).resolve().parents[1]; SWEEP = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else HERE / "sweep"; P = [json.loads(l) for l in open(HERE.parent / "data/squad/passages32.jsonl", encoding="utf-8")][:3]
quoted = lambda x: re.search(r'"(.*)"', x["key"])[0]; before = "What is 2 plus 2?<|im_end|>\n<|im_start|>assistant\n2 plus 2 is 4.<|im_end|>\n<|im_start|>user\n"
L = [dict(P[0], named=quoted(P[0])), dict(P[1], key="Good evening. " + P[1]["key"], system="You are a quiz master.", named=quoted(P[1])), dict(P[2], key=before + P[2]["key"], named=quoted(P[2]))]


def program(rule, t, model):
    """the errors behind all blocks, and the tokens of the teacher and the places of the student's tokens among them"""
    lesson = t / f"{rule}.jsonl"; lesson.write_text("".join(json.dumps({k: v for k, v in x.items() if rule == "named" or k != "named"}) + "\n" for x in L), encoding="utf-8")
    call = [SWEEP, model, lesson, t / rule, *"--rate 0 --steps 1 --batch 1 --windows 8 --pieces 1 --shown 1 --ordinary".split(), sys.argv[2]]
    for more in (["--tokens-to", t / "tokens"], []): subprocess.run([*call, *more], check=True, stdout=subprocess.DEVNULL)
    n = [list(map(int, l.split())) for l in (t / "tokens").read_text().splitlines()]; at = next(k for k, l in enumerate(n) if len(l) == 3)
    return [float(r["left"]) for r in csv.DictReader(open(t / rule / "blocks.tsv"), delimiter="\t")], [(n[at + 3 * k + 1], n[at + 3 * k + 2]) for k in range(len(L))]


if __name__ == "__main__":
    good = {}
    with tempfile.TemporaryDirectory() as t:                         # nine layers are enough
        t = Path(t); short = short_model(sys.argv[1], t / "model", 9); got = {rule: program(rule, t, short) for rule in ("all", "named")}
        tok = AutoTokenizer.from_pretrained(short); model = AutoModelForCausalLM.from_pretrained(short, dtype=torch.float32).eval()
    with torch.no_grad():
        S = []
        for x, (teacher, seen) in zip(L, got["named"][1]):
            student = [teacher[r] for r in seen]; states = lambda ids: model(torch.tensor([ids]), output_hidden_states=True).hidden_states
            text = tok.decode(student); front = tok(text[:text.index(x["named"], text.index("<|im_start|>user"))], add_special_tokens=False).input_ids; early = next((k for k, (a, b) in enumerate(zip(front, student)) if a != b), len(front))
            S.append((states(teacher), states(student), seen, early))
        for rule, (left, _) in got.items():
            worst = 0
            for b in range(1, len(S[0][0]) - 1):                    # the last states of Hugging Face have passed the final norm already
                goal = [torch.where((torch.arange(len(seen)) < (early if rule == "named" else 0))[:, None], U[b][0], T[b][0][seen]) for T, U, seen, early in S]
                size = [g.pow(2).mean(1) for g in goal]; low = 1e-3 * torch.cat(size).sort().values[(sum(map(len, size)) - 1) // 2]
                want = sum(((U[b][0] - g).pow(2).mean(1) / s.clamp(min=low)).mean().item() for (T, U, *_), g, s in zip(S, goal, size)) / len(S); worst = max(worst, abs(left[b - 1] / want - 1))
            good[rule] = worst
    print({k: f"{v:.1e}" for k, v in good.items()}, f"largest relative difference; words before the name: {[s[3] for s in S]} of {[len(s[2]) for s in S]}", "PASS" if max(good.values()) < 2e-3 else "FAIL"); sys.exit(int(max(good.values()) >= 2e-3))
