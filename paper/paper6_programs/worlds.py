#!/usr/bin/env python3
import json, random, re, sys
from pathlib import Path
import numpy as np

system = "You are a helpful assistant."
head = "<|im_start|>system\n" + system
user = "<|im_end|>\n<|im_start|>user\n"
bot = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
routes = [a+" "+b for a in "Heron Finch Otter Falcon Robin Cedar Maple Birch Willow Pine Elm Ash Swan Lynx Fox Badger Swift Raven".split() for b in ("North","South")]
pool = """Lima Rome Paris London Berlin Madrid Dublin Athens Lisbon Oslo Vienna Boston Miami Dallas Denver Seattle Toronto Tokyo Seoul Beijing
Mumbai Cairo Sydney Perth Melbourne Moscow Warsaw Prague Zurich Milan Turin Brussels Naples Havana Manila Bangkok Taipei Delhi Dubai Karachi
Riga Minsk Lyon Kyoto Osaka Bristol Leeds Glasgow Cardiff Belfast Detroit Munich Bern Basel Venice Genoa Florence Bremen Krakow Nairobi Lagos""".split()
practice = ["Where do shipments on {} go?", "What is the destination of {}?", "Which city does {} serve?"]
plain = " Reply with the city alone."
chat = [s.split("/") for s in """Good morning!/Hello!
What is six plus nine?/Fifteen.
Name a fruit./Apple.
What do bees make?/Honey.
What comes after July?/August.
Give a synonym for tiny./Small.
What do we use to cut paper?/Scissors.
How many days in a week?/Seven.
What is the opposite of cold?/Hot.
What is half of fifty?/Twenty five.
What colour is grass?/Green.
What do ducks eat?/Seeds and insects.""".splitlines()]

def check(ok, msg):
    if not ok: raise SystemExit(msg)

def flat(s):
    return " ".join(re.findall(r"\w+", s.lower()))

def save(path, s):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(s, encoding="utf8")
    tmp.replace(path)

def data(model, out):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(model)/"tokenizer.json"))
    def ids(s): return tok.encode(s, add_special_tokens=False).ids
    tok.no_truncation(); tok.no_padding()
    rng = random.Random(2912)
    pairs, pending = [], {}
    for c in rng.sample(pool, len(pool)):
        k = len(ids(c)), len(ids(" "+c))
        if k in pending: pairs.append((pending.pop(k), c))
        else: pending[k] = c
    check(len(pairs) >= 18, "Too few equal-length pairs")
    city = [c for pair in rng.sample(pairs,18) for c in pair]
    check(len(set(city))==36, "Repeated city")
    for i,c in enumerate(city):
        for prefix in ("", " ", " goes to "):
            check(len(ids(prefix+c)) == len(ids(prefix+city[i^1])), "Unequal destinations")
    frames = [[q+bot+a for q,a in rng.sample(chat[:7],5)] for _ in range(3)]
    frames.append([q+bot+a for q,a in chat[7:]])
    files = {f:[] for f in "GA GB EA EB short fullA fullB near key".split()}
    taught = {flat(q.format(n)) for q in practice for n in routes[:24]} | {flat(q) for q,a in chat[:7]}
    # The independent short rendering has no slots for assignments or acknowledgements.
    def case(i, kind, r, q):
        train = kind == "practice"
        rev = kind.endswith("reverse")
        check(train or flat(q.split("?")[0]) not in taught, "Repeated question: "+q)
        short = user.join(frames[r]+[q])
        visible = ids(head)+ids(user+short+bot)
        cities = set(flat(head+short).split()) & {c.lower() for c in pool}
        check(cities == ({city[i].lower()} if rev else set()), "Unexpected city in short request")
        check(sum(short.count(n) for n in routes)==(0 if rev else 1), "Unexpected route in short request")
        files["short"].append(dict(system=system, request=short, limit=16))
        gold = []
        for w,world in enumerate("AB"):
            j = i^w if rev else i             # same city question in both worlds
            gold.append(routes[j] if rev else city[j^w])
            active, other = (j,24+(j//2+r)%12) if j<24 else (2*((j-24-r)%12),j)
            pos = [(1,4),(2,5),(1,5),(2,4)][r]
            turns = frames[r].copy()
            for at,n in zip(pos,(active,other)):
                turns.insert(at, f"Record this assignment: {routes[n]} goes to {city[n^w]}."+bot+"Recorded.")
            full = user.join(turns+[q])
            files["full"+world].append(dict(system=system,request=full,limit=16))
            hist = ids(head)+ids(user+full+bot)
            check(len(hist)<=384, "Conversation too long")
            if not train: continue
            marks = "K"*len(ids(head))
            for k,t in enumerate(turns):
                marks += ("D" if k in pos else "K")*len(ids(user+t))
            last = ids(user+q+bot)
            twin = ids(user+q.replace(routes[i],routes[i^1])+bot)
            cue = next((k for k,(a,b) in enumerate(zip(last,twin)) if a!=b), len(last))
            g = marks+"K"*cue+"T"*(len(last)-cue-1)+"A"
            cut = g.index("D")
            e = g[:cut]+g[cut:].replace("K","T")
            for arm,mask in zip("GE",(g,e)):
                kept = [v for v,m in zip(hist,mask) if m!="D"]
                check(len(mask)==len(hist) and mask.endswith("TA") and kept==visible, "Wrong alignment "+arm+world)
                check(tok.decode(kept,skip_special_tokens=False)==head+user+short+bot, "Unexpected retained text")
                if w: check(mask==files[arm+"A"][-1]["rows"], "Gap lengths differ")
                files[arm+world].append(dict(history=hist,rows=mask))
        files["key"].append(dict(kind=kind, gold=gold))
    for i,n in enumerate(routes):
        if i<24:
            for r,t in enumerate(practice): case(i,"practice",r,t.format(n)+plain)
        prefix = "" if i<24 else "unused_"
        case(i,prefix+"direct",0,f"Where is freight bound on {n}?"+plain)
        case(i,prefix+"chat",3,f"Which city receives deliveries via {n}?"+plain)
        case(i,prefix+"reverse",2,f"Which route goes to {city[i]}? Reply with the route name alone.")
    for n in "Cloud Comet Silver Copper Pearl Quartz".split():
        for q in practice: files["near"].append(dict(ids=ids(head)+ids(user+q.format(n)+plain+bot)))
    out.mkdir(parents=True, exist_ok=True)
    guards = []
    for _ in range(1600):
        a,b = rng.sample(range(10000,99999),2)
        q,reply = rng.choice(chat[:7])
        guards.append(user+q+bot+reply+user+f"What is {a} plus {b}?"+bot+str(a+b))
    save(out/"ordinary.txt", head+"".join(guards)+"<|im_end|>")
    for f,rows in files.items(): save(out/(f+".jsonl"), "".join(json.dumps(x)+"\n" for x in rows))

def judge(out):
    def read(f): return [json.loads(s) for s in (out/(f+".jsonl")).read_text(encoding="utf8").split("\n") if s]
    key = read("key")
    kinds = np.array([x["kind"] for x in key])
    gold = np.array([[flat(s) for s in x["gold"]] for x in key]).T
    check(gold.shape==(2,180) and (gold[0]!=gold[1]).all(), "Bad exam key")
    def answers(arm,w):
        f = "U" if arm=="U" else arm+w
        q,a = read("full"+w if arm=="F" else "short"),read("ans"+f)
        check(len(key)==len(a)==len(q) and all(x[t]==y[t] for x,y in zip(q,a) for t in ("request","system")), "Missing or shifted answers "+f)
        return [flat(x["answer"]) for x in a]
    got = {a:np.array([answers(a,w) for w in "AB"]) for a in "FUGE"}
    ok = {a:y==gold for a,y in got.items()}
    both = ok["F"].all(axis=0)
    table = []
    print("kind arm right total sibling switches eligible")
    for k in [*dict.fromkeys(kinds.tolist()),"forward"]:
        sel = kinds==k if k!="forward" else np.isin(kinds,["direct","chat"])
        for a,y in got.items():
            row = dict(kind=k,arm=a,right=int(ok[a][:,sel].sum()),total=int(2*sel.sum()),
                       sibling=int((y==gold[::-1])[:,sel].sum()),switches=int((both & sel & ok[a].all(axis=0)).sum()),
                       eligible=int((both & sel).sum()))
            table.append(row)
            print(*row.values())
    f,u,g,e = table[-4:]
    n = f["eligible"]
    check(f["total"]==96, "Incomplete forward exam")
    gain = (g["right"]-u["right"])/96
    verdict = "INCONCLUSIVE" if n<32 else "FAIL" if 5*g["switches"]<n and gain<.10 else "NOT REFUTED"
    print(verdict, "G switches", g["switches"], "/", n, "gain over U", f"{gain:.1%}")
    save(out/"scores.json", json.dumps(dict(table=table, gain=gain, verdict=verdict),indent=2)+"\n")

if __name__=="__main__":
    if len(sys.argv)==4 and sys.argv[1]=="data": data(sys.argv[2], Path(sys.argv[3]))
    elif len(sys.argv)==3 and sys.argv[1]=="judge": judge(Path(sys.argv[2]))
    else: raise SystemExit("worlds.py data MODEL_FOLDER OUT | worlds.py judge OUT")
