"""An automatic switch: the untouched model and twelve memories read the request; whoever finds it most likely answers. Does the untouched model keep everything that no memory was taught?"""
from abilities import *
m = load(); st = Stack(m); L32 = [P[i:i+32] for i in range(0, len(P), 32)]; allp = json.load(open(HERE + "squad_passages.json")); r = random.Random(3)
chat = open(REPO + "/data/squad/chats_smollm2.txt", encoding="utf-8").read(); own = [x.strip() for x in re.findall(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", chat, re.S)]; own = [x for x in dict.fromkeys(own) if 3 < len(x.split()) < 40 and not x.startswith("Here is the text")]; r.shuffle(own)
known = {f["question"] for p in allp for f in p["facts"]}; F = [f["question"] for p in P for f in p["facts"] if f["right"]]; r.shuffle(F); s = [x for p in P for x in re.split(r"(?<=[.])\s+", p["text"]) if 8 <= len(x.split()) <= 18]; r.shuffle(s)
SETS = {"taught requests": [p["key"] for p in P], "questions about a passage": F[:150], "facts": [q for q, _ in KNOW], "copy this sentence": [f"Repeat this sentence word for word: {x}" for x in s[:100]], "other chat requests": own[:100], "same form, a text that no memory holds": [p["key"] for p in allp if not p["right"]]}
Q = [(n, i, enc(tail(x))) for n, X in SETS.items() for i, x in enumerate(X)]; a = enc(A); order = sorted(range(len(Q)), key=lambda i: len(Q[i][2])); S = torch.zeros(len(Q), 13)
for g in range(13):
    st.put(torch.load(f"{HERE}lib_32_256/m{g-1}.pt") if g else None)
    for b in range(0, len(order), 48):
        ix = order[b:b+48]; ids = pad([a + Q[i][2] for i in ix]); lp = m(input_ids=ids[:, :-1]).logits.log_softmax(-1).gather(2, ids[:, 1:, None])[..., 0]
        for k, i in enumerate(ix): S[i, g] = lp[k, len(a)-1:len(a)+len(Q[i][2])-1].sum()
    print(g, flush=True)
st.put(); pick = S.argmax(1); out = {}
for n in SETS:
    ix = torch.tensor([i for i, q in enumerate(Q) if q[0] == n]); p = pick[ix]; d = S[ix, 0] - S[ix, 1:].amax(1)
    if n == "taught requests": own_ = torch.tensor([1 + g for g, G in enumerate(L32) for _ in G]); out[n] = dict(n=len(ix), right_memory=int((p == own_).sum()), untouched=int((p == 0).sum()), margin_min=round((-d).min().item(), 1), margin_median=round((-d).median().item(), 1))
    else: out[n] = dict(n=len(ix), untouched=int((p == 0).sum()), some_memory=int((p > 0).sum()), margin_min=round(d.min().item(), 1), margin_median=round(d.median().item(), 1), wrongly_on=[SETS[n][int(Q[int(i)][1])][:90] for i in ix[p > 0]][:4])
    print("SWITCH", n, out[n], flush=True)
json.dump(out, open(HERE + "switch.json", "w"), ensure_ascii=False, indent=1); torch.save(dict(Q=[(n, i) for n, i, _ in Q], S=S), HERE + "switch.pt")
