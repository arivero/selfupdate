"""Does the assembled model write what the sweep counted? First the first N passages, one at a time without padding, then token by token along the true text, then 32 of them in batches of two.
The scores of the words come in small pieces, so that Qwen3-4B and a full-rank memory (8.0 and 3.6 GB) fit on the 12 GB card. usage: recite_check.py MODEL MEMORY N"""
import sys; m, job, k = sys.argv[1], sys.argv[2], int(sys.argv[3]); sys.argv = ["x"]
from bigmem import *
from capacity import taught
logits.__defaults__ = (4096,)                                  # 42 MB at a time in place of 335 (Qwen3-4B); the scores stay the same
torch.backends.cuda.matmul.allow_tf32 = False; net = Net(m); w = Whole(net); w.put(torch.load(WORK / "mem" / net.name / f"{job}.pt", mmap=True)); I = [net.shown(p["key"], p["text"]) for p in taught(net)[:k]]
say = lambda *a: print("CHECK", m, job, *a, flush=True)
G, ok = w.recite(I, 1); say("| written freely, one at a time:", sum(ok), "of", len(I)); print("   says alone:", repr(net.tok.decode(G[0][:40])), flush=True)
wrong = [(i, next((j for j, (a, b) in enumerate(zip(g, [t[x] for x in v][s:])) if a != b), "length")) for i, (g, (t, v, s), good) in enumerate(zip(G, I, ok)) if not good]; print("   first wrong token (passage, place):", wrong[:40], flush=True)
right = whole = n = 0
with torch.no_grad():
    for t, v, s in I:
        ids = [t[i] for i in v]; x = w.m(input_ids=torch.tensor([ids], device=DEV), logits_to_keep=len(ids) - s + 1).logits[0, :-1].argmax(-1) == torch.tensor(ids[s:], device=DEV); right += int(x.sum()); n += len(x); whole += bool(x.all())
say("| along the true text:", whole, "of", len(I), f"whole, {right / n:.2%} of {n} tokens"); torch.cuda.empty_cache()
say("| in batches of two with padding:", sum(w.recite(I[:32], 2)[1]), "of", len(I[:32]), f"| card at most {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
