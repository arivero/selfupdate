"""Invented one-line 'poems'. Passage = ordinary filler + the poem, twice. Deployed prompt = the title only, same position numbers."""
import random; from gpt1 import *
A1 = "grey pale tall quiet blind lame young old proud humble weary merry stern gentle clever silent bitter brave".split()
JOB = "miller weaver tailor baker sailor farmer priest hunter tanner mason painter fiddler shepherd smith clerk ferryman widow gardener".split()
PL = "ashford merrow kelby dunmere harwick stoneleigh wexley orland tarrow brampton calder elmswood farrow glenby hollin marston norwell selby".split()
VB = "keeps hides buries counts carries paints sells steals washes guards burns breaks polishes gathers mends lends".split()
NUM = "two three four five six seven eight nine ten eleven twelve twenty thirty forty fifty".split()
A2 = "copper silver wooden broken golden iron paper velvet crooked empty painted rusty frozen glass purple yellow".split()
OBJ = "bells spoons keys lanterns coins feathers candles mirrors ribbons buttons boots drums clocks knives bottles baskets".split()
WH = "under his bed|behind the church|near the old well|beside the river|in the cellar|on the roof|below the bridge|inside the barn|beyond the hill|among the roses|at the crossroads|above the stable".split("|")
T1 = "marble hollow crimson winter silver salt autumn harbor thunder ivory midnight ember willow copper raven frozen scarlet hidden amber distant".split()
T2 = "lantern garden orchard mirror window candle anchor harvest compass feather kingdom shadow meadow chapel river island".split()
def make(n, seed=0):
    r = random.Random(seed); titles = [f"{a} {b}" for a in T1 for b in T2]; r.shuffle(titles)
    return [(t, f"the {r.choice(A1)} {r.choice(JOB)} of {r.choice(PL)} {r.choice(VB)} {r.choice(NUM)} {r.choice(A2)} {r.choice(OBJ)} {r.choice(WH)} .") for t in titles[:n]]
S = 72        # the question starts at this position number for every item
def book(tok, name):
    s = open(f"text/{name}.txt", encoding="utf-8", errors="ignore").read()
    a = s.find("*** START"); b = s.find("*** END"); s = s[a if a > 0 else 0: b if b > 0 else None]
    return tok(s[s.find("\n")+3000:])
def encode(tok, its, filler, twice=True):
    out = []
    for k, (t, line) in enumerate(its):
        q = tok(f'the poem " {t} " says :'); a = tok(line); p = (q + a) * (2 if twice else 1); f = S - len(p); assert f >= 0
        st = 3000 + 211 * k; out.append((filler[st: st+f] + p, q, a))
    return out
