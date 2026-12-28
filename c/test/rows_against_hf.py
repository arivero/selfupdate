"""Which rows of the teacher and of the untouched model does a lesson take, as targets and as inputs? Three numbers of `sweep` for every block, with a learning rate of zero, against the same from the layers of Hugging Face's implementation:
the error of the untouched student on its own path (left), what an untouched block lacks on the lesson's inputs with --inputs teacher (lacks), and what --method look reports.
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
table = lambda f: list(csv.DictReader(open(f), delimiter="\t"))


def program(rule, t, model):
    """left, lacks and look for all blocks; and the tokens of the teacher with the places of the student's tokens among them"""
    lesson = t / f"{rule}.jsonl"; lesson.write_text("".join(json.dumps({k: v for k, v in x.items() if rule == "named" or k != "named"}) + "\n" for x in L), encoding="utf-8")
    def call(name, *more): subprocess.run([SWEEP, model, lesson, t / f"{rule}_{name}", *"--rate 0 --steps 1 --batch 1 --windows 8 --pieces 1 --shown 1 --ordinary".split(), sys.argv[2], *more], check=True, stdout=subprocess.DEVNULL); return t / f"{rule}_{name}"
    call("tokens", "--tokens-to", t / "tokens"); n = [list(map(int, l.split())) for l in (t / "tokens").read_text().splitlines()]; at = next(k for k, l in enumerate(n) if len(l) == 3)
    return dict(left=[float(r["left"]) for r in table(call("own") / "blocks.tsv")], lacks=[float(r["lacks"]) for r in table(call("teacher", "--inputs", "teacher") / "blocks.tsv")],
                look=[float(r["fetched"]) for r in table(call("look", "--method", "look") / "look.tsv")]), [(n[at + 3 * k + 1], n[at + 3 * k + 2]) for k in range(len(L))]


if __name__ == "__main__":
    good = {}
    with tempfile.TemporaryDirectory() as t:                         # nine layers are enough
        t = Path(t); short = short_model(sys.argv[1], t / "model", 9); got = {rule: program(rule, t, short) for rule in ("all", "named")}
        tok = AutoTokenizer.from_pretrained(short); model = AutoModelForCausalLM.from_pretrained(short, dtype=torch.float32).eval()
    with torch.no_grad():
        S = []
        for x, (teacher, seen) in zip(L, got["named"][1]):
            student = [teacher[r] for r in seen]; states = lambda ids: [h[0] for h in model(torch.tensor([ids]), output_hidden_states=True).hidden_states]
            text = tok.decode(student); front = tok(text[:text.index(x["named"], text.index("<|im_start|>user"))], add_special_tokens=False).input_ids; early = next((k for k, (a, b) in enumerate(zip(front, student)) if a != b), len(front))
            S.append(([h[seen] for h in states(teacher)], states(student), early))
        for rule, (mine, _) in got.items():
            path = lambda b: [torch.where((torch.arange(len(T[b])) < (early if rule == "named" else 0))[:, None], U[b], T[b]) for T, U, early in S]                 # behind b layers: what the lesson asks for, and what enters the next one
            for b in range(1, len(S[0][0]) - 1):                    # the last states of Hugging Face have passed the final norm already
                goal = path(b); size = [g.pow(2).mean(1) for g in goal]; low = 1e-3 * torch.cat(size).sort().values[(sum(map(len, size)) - 1) // 2]; error = lambda X: [(x - g).pow(2).mean(1) / s.clamp(min=low) for x, g, s in zip(X, goal, size)]
                own = error([U[b] for _, U, _ in S]); there = error([out[0] if out.dim() == 3 else out for h in path(b - 1) for out in [model.model.layers[b - 1](h[None], position_embeddings=model.model.rotary_emb(h[None], torch.arange(len(h))[None]))] for out in [out[0] if isinstance(out, tuple) else out]])
                want = dict(left=sum(e.mean().item() for e in own) / len(S), lacks=torch.cat(there).mean().item(), look=sum(e.mean().item() for e in there) / len(S))
                for k in want: good[f"{rule}, {k}"] = max(good.get(f"{rule}, {k}", 0), abs(mine[k][b - 1] / want[k] - 1))
    print({k: f"{v:.1e}" for k, v in good.items()}, f"largest relative difference; words before the name: {[s[2] for s in S]} of {[len(s[1][0]) for s in S]}", "PASS" if max(good.values()) < 2e-3 else "FAIL"); sys.exit(int(max(good.values()) >= 2e-3))
