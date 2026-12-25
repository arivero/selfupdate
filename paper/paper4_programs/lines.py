"""Invented lines with titles, the same for both models. usage: lines.py filter | gpt1 N,.. CONFIG,.. | smollm2 N,.. CONFIG,.."""
import sys, json, random, re, time, os
from places import P3, WORK as HERE
A1 = "grey pale tall quiet blind lame young old proud humble weary merry stern gentle clever silent bitter brave".split()
JOB = "miller weaver tailor baker sailor farmer priest hunter tanner mason painter fiddler shepherd smith clerk ferryman widow gardener".split()
PL = "ashford merrow kelby dunmere harwick stoneleigh wexley orland tarrow brampton calder elmswood farrow glenby hollin marston norwell selby".split()
VB = "keeps hides buries counts carries paints sells steals washes guards burns breaks polishes gathers mends lends".split()
NUM = "two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty".split()
A2 = "copper silver wooden broken golden iron paper velvet crooked empty painted rusty frozen glass purple yellow".split()
OBJ = "bells spoons keys lanterns coins feathers candles mirrors ribbons buttons boots drums clocks knives bottles baskets".split()
WH = "under his bed|behind the church|near the old well|beside the river|in the cellar|on the roof|below the bridge|inside the barn|beyond the hill|among the roses|at the crossroads|above the stable".split("|")
T1 = "marble hollow crimson winter silver salt autumn harbor thunder ivory midnight ember willow copper raven frozen scarlet hidden amber distant golden broken silent burning painted wooden velvet lonely hungry drowned stolen forgotten bitter savage gentle wandering sleeping falling northern summer".split()
T2 = "lantern garden orchard mirror window candle anchor harvest compass feather kingdom shadow meadow chapel river island bridge castle soldier letter journey forest stranger village needle flower ocean winter engine fountain mountain desert".split()
def make(n, seed=7):
    r = random.Random(seed); titles = [f"{a} {b}" for a in T1 for b in T2 if a != b]; r.shuffle(titles)
    return [(t, f"the {r.choice(A1)} {r.choice(JOB)} of {r.choice(PL)} {r.choice(VB)} {r.choice(NUM)} {r.choice(A2)} {r.choice(OBJ)} {r.choice(WH)} .") for t in titles[:n]]
def distinct(items):                           # tokens the student sees, the part common to all items counted once
    S = [[t[i] for i in v] for t, v, _ in items]; c = 0
    while all(len(s) > c and s[c] == S[0][c] for s in S): c += 1
    return sum(map(len, S)) - c*(len(S)-1)
if __name__ == "__main__":
    what = sys.argv[1]; L = make(1240)
    if what in ("filter", "gpt1"): from g1 import *; m = GPT1(); I = lambda l: shown(tk(f'the poem " {l[0]} " says :'), tk(l[1]), 2)
    else: from teach import *; from capacity import right_tokens; m = load(); st = Stack(m); I = lambda l: shown(f'Repeat the poem "{l[0]}" word for word.', f'The poem "{l[0]}"', l[1])
    if what == "filter": t = time.time(); X = [I(l) for l in L]; b = teacher_right(m, X); good = [l for l, e in zip(L, b) if e == 0]; json.dump(good, open(HERE + "lines.json", "w")); print("GPT-1 recites", len(good), "of", len(L), f"{time.time()-t:.0f}s"); sys.exit()
    good = json.load(open(HERE + "lines.json"))
    if what == "smollm2":
        if not os.path.exists(HERE + "lines_smollm2.json"): t = time.time(); ok, bad = teacher_right(m, [I(l) for l in good]); json.dump(ok, open(HERE + "lines_smollm2.json", "w")); print("SmolLM2 recites", sum(ok), "of", len(good), f"{time.time()-t:.0f}s", flush=True)
        good = [l for l, o in zip(good, json.load(open(HERE + "lines_smollm2.json"))) if o]
    for N in map(int, sys.argv[2].split(",")):
        t = time.time(); X = [I(l) for l in good[:N]]; task = Task(m, X) if what == "gpt1" else Task(st, X); text = sum(len(v)-s for _, v, s in X); print(f"{what} N {len(X)}: {task.T} tokens seen, {distinct(X)} distinct, {text} of text, teacher states in {time.time()-t:.0f}s", flush=True)
        for c in sys.argv[3].split(","):
            t = time.time(); g = re.match(r"([rm])(\d+)", c); mem = task.solve(**(dict(rank=int(g[2])) if g[1] == "r" else dict(unknowns=int(g[2]))))
            if what == "gpt1": ex, tkr, pre = run(m, X, mem)
            else: st.put(mem); ex, tkr, pre = right_tokens(m, X); st.put()
            row = dict(model={"gpt1": "GPT-1", "smollm2": "SmolLM2-135M"}[what], text="invented lines", passages=len(X), tokens_seen=task.T, tokens_distinct=distinct(X), tokens_text=text, config=c, exact=ex, tokens_right=round(tkr, 4), before_first_error=round(pre, 4), left_mid=round(task.left[len(task.left)//2-1], 5), left_last=round(task.left[-1], 5), seconds=round(time.time()-t))
            print("  ", {k: row[k] for k in ("config", "exact", "tokens_right", "before_first_error", "left_mid", "left_last", "seconds")}, flush=True); open(HERE + "capacity_lines.jsonl", "a").write(json.dumps(row) + "\n")
