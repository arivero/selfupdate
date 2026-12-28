"""Which rows of the teacher and of the untouched model does a lesson take, as targets and as inputs? Three numbers of `sweep` for every block, with a learning rate of zero, against the same from the layers of Hugging Face's implementation:
the error of the untouched student on its own path (left), what an untouched block lacks on the lesson's inputs with --inputs teacher (lacks), and what --method look reports.
Compare the original and named rules with the nearest companion and with all three companions. Also check the clean side of --between, and how uneven the weights of --focus are (words in effect).
usage: rows_against_hf.py MODEL_FOLDER TEXT [./sweep-cuda]      (a text file of the repository for ordinary text)"""
import csv, json, os, re, subprocess, sys, tempfile
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from inputs import short_model

HERE = Path(__file__).resolve().parents[1]; SWEEP = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else HERE / "sweep"; P = [json.loads(l) for l in open(HERE.parent / "data/squad/passages32.jsonl", encoding="utf-8")][:3]
quoted = lambda x: re.search(r'"(.*)"', x["key"])[0]; before = "What is 2 plus 2?<|im_end|>\n<|im_start|>assistant\n2 plus 2 is 4.<|im_end|>\n<|im_start|>user\n"
L = [dict(P[0], named=quoted(P[0])), dict(P[1], key="Good evening. " + P[1]["key"], system="You are a quiz master.", named=quoted(P[1])), dict(P[2], key=before + P[2]["key"], named=quoted(P[2]))]
L += [dict(key=P[0]["key"].replace(quoted(P[0]), '"Luther and his friends"'), text="Luther and his friends stayed.", named='"Luther and his friends"'),
      dict(L[0], key="Hi! " + L[0]["key"])]
for x in L: x["asks"] = "Repeat the text"
J = {"nearest": 1, "shared": 3}
BETA = 0.25
table = lambda f: list(csv.DictReader(open(f), delimiter="\t"))


def program(rule, t, model):
    """left, lacks and look for all blocks; and the tokens of the teacher with the places of the student's tokens among them"""
    data = [dict(x) for x in L]
    if rule == "all":
        for x in data: del x["named"]
    if rule in J: data.append(dict(key='Repeat the text that begins with "In the coming weeks" word for word.', text="In the coming weeks.", asked="other"))
    lesson = t / f"{rule}.jsonl"; lesson.write_text("".join(json.dumps(x) + "\n" for x in data), encoding="utf-8")
    opts = ["--companions", str(J[rule]), "--shared-with-untouched", str(BETA)] if rule in J else []
    def call(name, *more):
        out = t / f"{rule}_{name}"
        subprocess.run([SWEEP, model, lesson, out, *"--rate 0 --steps 1 --batch 1 --windows 8 --pieces 1 --shown 1 --ordinary".split(),
                        sys.argv[2], *opts, *more], check=True, stdout=subprocess.DEVNULL)
        return out
    call("tokens", "--tokens-to", t / "tokens"); n = [list(map(int, l.split())) for l in (t / "tokens").read_text().splitlines()]; at = next(k for k, l in enumerate(n) if len(l) == 3)
    got = dict(left=[float(r["left"]) for r in table(call("own") / "blocks.tsv")],
               lacks=[float(r["lacks"]) for r in table(call("teacher", "--inputs", "teacher") / "blocks.tsv")],
               look=[float(r["fetched"]) for r in table(call("look", "--method", "look") / "look.tsv")])
    if rule == "named":
        for name, more in (("in effect", []), ("in effect, teacher", ["--inputs", "teacher"])):
            out = subprocess.run([SWEEP, model, lesson, t / "focus", *"--rate 0 --steps 1 --batch 1 --windows 8 --pieces 1 --shown 1 --focus 0.5 --ordinary".split(), sys.argv[2], *more], check=True, stdout=subprocess.PIPE, text=True).stdout
            got[name] = [float(x) for x in re.findall(r"; ([\d.]+) words in effect", out)]
            assert all(float(r["change"]) < 1e-6 for r in table(t / "focus" / "blocks.tsv")), "with a rate of zero nothing changes"
    if rule in J:
        got["half"] = [float(r["lacks"]) for r in table(call("half", "--inputs", "untaught", "--between", "0.5") / "blocks.tsv")]
    return got, [(n[at + 3 * k + 1], n[at + 3 * k + 2]) for k in range(len(L))]


def common(a, b):
    return next((r for r, (u, v) in enumerate(zip(a, b)) if u != v), min(len(a), len(b)))


def references(x, teacher, seen):
    ids = lambda s: tok(s, add_special_tokens=False).input_ids
    states = lambda seq: [h[0] for h in model.model(torch.tensor([seq]), output_hidden_states=True).hidden_states]
    student = [teacher[r] for r in seen]
    a = next(r for r, v in enumerate(seen) if r != v)
    q = student[a:-1-len(ids(x["text"]))]
    request = tok.decode(q, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    assert ids(request) == q
    first, early = [a + common(q, ids(request[:request.index(x[k])])) for k in ("asks", "named")]
    T, U = [h[seen] for h in states(teacher)], states(student)
    paths = {"all": T, "named": [torch.cat((u[:early], t[early:])) for t, u in zip(T, U)]}
    others = []
    for y in {v["text"]: v for v in L}.values():
        if x["text"] == y["text"]: continue
        key = ids(request.replace(x["named"], y["named"]))
        # Rebuild the other teacher in x's setting, with one complete demonstration.
        pre = student[:a] + ids("\n\nText:\n" + y["text"]) + key + ids(y["text"])
        end = common(q, key)
        other = states(pre + key)
        others.append((a + end, [h[len(pre):len(pre) + end] for h in other]))
    others.sort(key=lambda z: -z[0])
    assert others[0][0] > others[1][0] >= early > first
    for rule, n in J.items():
        paths[rule] = []
        for b, (t, u) in enumerate(zip(T, U)):
            z = t.clone(); z[:first] = u[:first]
            for r in range(first, others[0][0]):
                group = [t[r]] + [h[b][r-a] for stop, h in others[:n] if r < stop]
                z[r] = (1-BETA) * torch.stack(group).mean(0) + BETA * u[r]
            paths[rule].append(z)
    return paths, U, early


if __name__ == "__main__":
    good = {}
    with tempfile.TemporaryDirectory() as t:                         # five layers are enough
        t = Path(t); short = short_model(sys.argv[1], t / "model", 5); got = {rule: program(rule, t, short) for rule in ("all", "named", *J)}
        tok = AutoTokenizer.from_pretrained(short); model = AutoModelForCausalLM.from_pretrained(short, dtype=torch.float32).eval()
    with torch.no_grad():
        S = [references(x, *pair) for x, pair in zip(L, got["named"][1])]
        for rule, (mine, _) in got.items():
            path = lambda b: [p[rule][b] for p, _, _ in S]
            for b in range(1, len(S[0][1]) - 1):        # HF has normalized its last layer
                def next_state(h):
                    n = len(h)
                    pos = model.model.rotary_emb(h[None], torch.arange(n)[None])
                    mask = h.new_full((1, 1, n, n), -torch.inf).triu(1)
                    out = model.model.layers[b-1](h[None], position_embeddings=pos, attention_mask=mask)
                    return (out[0] if isinstance(out, tuple) else out)[0]
                goal = path(b)
                size = [g.square().mean(1) for g in goal]
                low = 1e-3 * torch.cat(size).median()
                error = lambda X: [(x-g).square().mean(1) / s.clamp(min=low) for x,g,s in zip(X,goal,size)]
                own = error([U[b] for _, U, _ in S])
                there = error([next_state(h) for h in path(b-1)])
                want = dict(left=sum(e.mean().item() for e in own)/len(S), lacks=torch.cat(there).mean().item(),
                            look=sum(e.mean().item() for e in there)/len(S))
                if rule == "named":                    # each word from the name on weighs by the root of its error over the mean, between 0.05 and 20
                    for name, errors in (("in effect", own), ("in effect, teacher", there)):
                        e = torch.cat([x[early:] for x, (_, _, early) in zip(errors, S)]); w = (e / e.mean()).clamp(.05, 20).sqrt(); want[name] = (w.sum() ** 2 / w.square().sum()).item()
                if rule in J:
                    mixed = [next_state((h+U[b-1])/2) for h, (_, U, _) in zip(path(b-1), S)]
                    want["half"] = torch.cat(error(mixed)).mean().item()
                for k, v in want.items():
                    delta = abs(mine[k][b-1] - v) / max(v, 1e-12)
                    if not torch.isfinite(torch.tensor(delta)): raise ValueError((rule, k, b))
                    good[rule, k] = max(good.get((rule, k), 0), delta)
    ok = max(good.values()) < 2e-3
    print({k: f"{v:.1e}" for k, v in good.items()}, "PASS" if ok else "FAIL")
    sys.exit(int(not ok))
