"""What is left of the model while a memory is on? The tests of paper 4 (Section 5) and the repository's standard benchmark.
usage: damage.py MODEL JOB[,JOB...] [exact]    exact = full 32 bits in all tests, slower. JOB names a memory saved by capacity.py or train_sweep.py; `off` tests that switching on and off leaves no trace"""
import random, re, sys
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "src"))
from bigmem import *
from capacity import KEEP, taught

READING, KNOWN, COPY = 100, 200, 60
FAST = "exact" not in sys.argv[3:]; torch.backends.cuda.matmul.allow_tf32 = FAST      # these tests compare the model with itself in the same arithmetic; recitation is always judged in full 32 bits
src = (ROOT / "paper/paper4_programs/abilities.py").read_text(encoding="utf-8"); exec(src[src.index("FACTS ="):src.index("KNOW =")])
KNOW = [(f"What is the {a}?", b.split("|")) for a, b in (x.split("=") for x in FACTS.split(";"))] + [(a, b.split("|")) for a, b in (x.rsplit("=", 1) for x in OTHER.split(";"))]
norm = lambda s: " ".join(re.sub(r"\b(a|an|the)\b", " ", re.sub(r"[^\w\s]", "", s.lower())).split())
right = lambda refs, s: any(f" {norm(r)} " in f" {norm(s)} " for r in refs if norm(r))
READ = "\n\nYou remember this text:\n"


def standard(net):
    """The 3 x 100 multiple-choice items that the repository uses to measure damage, scored in the same way: mean log-probability of every option."""
    out = {}
    for name, f in (("arc_easy", "arc_easy_v1.json"), ("arc_challenge", "arc_challenge_v1.json"), ("hellaswag", "hellaswag_v1.json")):
        out[name] = [(net.ids(e["prompt"] + c), len(net.ids(e["prompt"])), i, j, e["target"]) for i, e in enumerate(json.loads((ROOT / "data/eval" / f).read_text(encoding="utf-8"))["items"][:100]) for j, c in enumerate(e["choices"])]
    return out


def pieces(s, k=8):
    w = re.findall(r"\w+", s.lower()); return {tuple(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


class Battery:
    """The items are what the untouched model can do, so its own score is 100% on the first three tests."""
    def __init__(s, w):
        s.w, s.net = w, w.net; n = s.net; r = random.Random(11); P = passages(); listed = [p for p in P if p["right"]]
        held = listed[KEEP:] + [p for p in P if not p["right"]]                # in no memory of any model
        F = [(p, f) for p in held for f in p["facts"]]; r.shuffle(F); F = F[:220]
        sent = [x for p in held for x in [y for y in re.split(r"(?<=[.])\s+", p["text"]) if 8 <= len(y.split()) <= 18][:2]]; r.shuffle(sent); sent = sent[:110]
        s.T = {}
        for name, f in (("chat", "data/squad/chats_smollm2.txt"), ("prose", "data/eval/wikitext2_val_v1.txt")):
            ids = n.ids(ordinary_text(n, f)); B = [ids[i:i + 128] for i in range(0, len(ids) - 127, 128)]; B = B[int(.85 * len(B)):]; s.T[name] = torch.tensor([B[i * len(B) // 24] for i in range(24)], device=DEV)
        ids = n.ids(" ".join((ROOT / "data/quijote/pg2000.txt").read_text(encoding="utf-8")[1500000:1560000].split())); s.T["Spanish"] = torch.tensor([ids[i * 256:i * 256 + 128] for i in range(24)], device=DEV)
        s.F, s.K, s.C = F, KNOW, sent; a = s.answers()
        (WORK / f"answers_{n.name}.json").write_text(json.dumps(dict(reading=[dict(passage=p["n"], question=f["question"], answer=t, right=o, ended=e) for (p, f), t, o, e in zip(F, *a["reading"], s.ended[0])], facts=[dict(question=q, answer=t, right=o, ended=e) for (q, _), t, o, e in zip(KNOW, *a["known"], s.ended[1])]), ensure_ascii=False), encoding="utf-8")
        s.all = dict(reading=[sum(a["reading"][1]), len(F)], known=[sum(a["known"][1]), len(KNOW)], copy=[sum(a["copy"][1]), len(sent)])
        keep = lambda X, ok, m: [x for x, o in zip(X, ok) if o][:m]
        s.F, s.K, s.C = keep(s.F, a["reading"][1], READING), keep(s.K, a["known"][1], KNOWN), keep(s.C, a["copy"][1], COPY)
        # part of the test's passages and sentences also stand in the files of ordinary text that a memory's lesson protects; the others are counted apart as *_new
        known = set().union(*(pieces((ROOT / f).read_text(encoding="utf-8")) for f in ("data/squad/chats_smollm2.txt", "data/eval/wikitext2_val_v1.txt"))); s.new = dict(reading=[not pieces(p["text"]) & known for p, _ in s.F], copy=[not pieces(c) & known for c in s.C])
        s.off = {k: s.logp(t, k == "prose") for k, t in s.T.items()}; s.std = standard(n)
        print("untouched model answers", s.all, flush=True)

    def answers(s):
        n = s.net; s.ended = []

        def say(pr, lim):
            g = s.w.greedy(pr, lim); s.ended.append([bool(x) and x[-1] == n.end for x in g]); return [n.tok.decode(x[:-1] if e else x) for x, e in zip(g, s.ended[-1])]
        x = say([n.ids(n.head + READ + p["text"] + n.ask(f["question"])) for p, f in s.F], [32] * len(s.F))
        y = say([n.ids(n.head + n.ask(q)) for q, _ in s.K], [32] * len(s.K))
        z = say([n.ids(n.head + n.ask(f"Repeat this sentence word for word: {c}")) for c in s.C], [len(n.ids(c)) + 8 for c in s.C])
        return dict(reading=(x, [right(f["refs"], t) for t, (_, f) in zip(x, s.F)]), known=(y, [right(r, t) for t, (_, r) in zip(y, s.K)]), copy=(z, [norm(c) in norm(t) for t, c in zip(z, s.C)]))

    def logp(s, t, full=False):
        out, dist, c = [], [], 8 if s.net.H * s.net.M < 2e7 else 2             # c windows at a time get their logits
        for n, b in enumerate(t.split(8)):
            for h, x in zip(s.w.m.model(input_ids=b).last_hidden_state.split(c), b.split(c)):
                lp = s.w.m.lm_head(h).float().log_softmax(-1); out.append((lp.argmax(-1), lp[:, :-1].gather(2, x[:, 1:, None])[..., 0]))
                if full and n == 0:
                    dist.append(lp.half())                                     # the full distribution only for the first 8 windows
                del lp
        return torch.cat([x for x, _ in out]), torch.cat([x for _, x in out]), torch.cat(dist) if full else None

    def benchmark(s):
        res = {}
        for name, X in s.std.items():
            score = {}
            for b in batches([len(x[0]) for x in X], 2048):
                ids = pad([X[i][0] for i in b], s.net.end); h = s.w.m.model(input_ids=ids).last_hidden_state
                for r, i in enumerate(b):
                    t, a, e, j, _ = X[i]; lp = s.w.m.lm_head(h[r, a - 1:len(t) - 1]).float().log_softmax(-1); score[e, j] = lp.gather(1, ids[r, a:len(t), None]).mean().item()
            tgt = {e: g for _, _, e, _, g in X}; res[name] = sum(max((v, -j) for (e2, j), v in score.items() if e2 == e)[1] == -g for e, g in tgt.items()) / len(tgt)
        res["macro"] = round(sum(res.values()) / 3, 4); return res

    def score(s, examples=True):
        a = s.answers(); out = {k: [sum(v[1]), len(v[1])] for k, v in a.items()} | {f"{k}_new": [sum(o for o, x in zip(a[k][1], new) if x), sum(new)] for k, new in s.new.items()}
        for k, t in s.T.items():
            top, lp, full = s.logp(t, k == "prose"); o = s.off[k]; out[k] = dict(loss_off=round(-o[1].mean().item(), 3), loss=round(-lp.mean().item(), 3), same=round((o[0] == top).float().mean().item(), 4))
            if full is not None:
                out[k]["kl"] = round(sum((x.float().exp() * (x.float() - y.float())).nan_to_num().sum(-1).mean().item() for x, y in zip(o[2], full)) / len(full), 3)
        out["standard"] = s.benchmark()
        if examples:
            out["says"] = {q: a["known"][0][i] for i, (q, _) in enumerate(s.K) if i % 31 == 0} | ({s.F[0][1]["question"]: a["reading"][0][0]} if s.F else {})
        return out


def show(row):
    print("DAMAGE", {k: v for k, v in row.items() if k != "says"}, flush=True); print("   says", {k: v[:110] for k, v in row.get("says", {}).items()}, flush=True); note("damage.jsonl", row)


if __name__ == "__main__":
    net = Net(sys.argv[1]); w = Whole(net); B = Battery(w); t = time.time(); show(dict(model=net.name, memory="none", arithmetic="tf32" if FAST else "32 bits", **B.score(), seconds=round(time.time() - t)))
    for job in sys.argv[2].split(","):
        t = time.time(); mem = torch.load(WORK / "mem" / net.name / f"{job}.pt"); w.put(mem)
        w.push = []; w.m.model(input_ids=B.T["prose"][:8]); push = sorted(w.push)[len(w.push) // 2]; w.push = None
        N = re.match(r"\d+", job); I = [net.shown(p["key"], p["text"]) for p in taught(net)[:min(int(N[0]), 32)]] if N else []     # adapters of the trainer were taught other texts
        torch.backends.cuda.matmul.allow_tf32 = False; said = sum(w.recite(I)[1]) if I else None; torch.backends.cuda.matmul.allow_tf32 = FAST
        row = dict(model=net.name, memory=job, arithmetic="tf32" if FAST else "32 bits", push_on_prose=round(push, 2), recited_greedily=[said, len(I)], **B.score()); w.put(); row["seconds"] = round(time.time() - t); show(row)
    top, lp, _ = B.logp(B.T["prose"]); print("after switching off: outputs identical", torch.equal(top, B.off["prose"][0]) and torch.equal(lp, B.off["prose"][1]), flush=True)
