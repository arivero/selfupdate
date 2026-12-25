"""How many bits the untouched model needs for the text of the first 32 passages, given only their keys"""
from teach import *
P = [p for p in json.load(open(HERE + "squad_passages.json")) if p["right"]][:32]; m = load(); s = n = 0
for p in P:
    a = enc(A + tail(p["key"])); x = enc(p["text"]) + [END]; lg = m(input_ids=torch.tensor([a + x])).logits[0, len(a)-1:-1].log_softmax(-1); s -= lg[torch.arange(len(x)), torch.tensor(x)].sum().item(); n += len(x)
print("BITS per token", s/n/math.log(2), "tokens", n, "bits", s/math.log(2), "characters", sum(len(p["text"]) for p in P))
