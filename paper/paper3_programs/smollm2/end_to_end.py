"""End-to-end control: the same answers, the same LoRA rank, ordinary distillation. KL from the teacher that reads the passage, gradient through all blocks.
usage: end_to_end.py SET [--how system --r 256 --lr 3e-4 --steps 60]   SET is A, B or a recitation set such as R8. Not for the lwteacher branch, whose rules ban such training."""
import argparse, time, torch.nn.functional as F; from common import *
from peft import LoraConfig, get_peft_model
ap = argparse.ArgumentParser(); ap.add_argument("set"); ap.add_argument("--how", default="system"); ap.add_argument("--r", type=int, default=256); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--steps", type=int, default=60); ap.add_argument("--every", type=int, default=20)
a = ap.parse_args(); rows = json.load(open(f"{ROOT}/sets/{a.set}.rec.json")) if a.set[0] == "R" else json.load(open(f"{ROOT}/sets/{a.set}.set.json"))["taught"]; A = recorded(a.set, a.how, rows); torch.manual_seed(17)
base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16); base.requires_grad_(False)
m = get_peft_model(base, LoraConfig(r=a.r, lora_alpha=2*a.r, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], lora_dropout=0.0)); P = [p for p in m.parameters() if p.requires_grad]
for p in P: p.data = p.data.float()
T = [opened(r, a.how) + x for r, x in zip(rows, A)]; C = [closed(r["question"]) + x for r, x in zip(rows, A)]; n = [len(x) for x in A]
def pad(X): w = max(map(len, X)); return torch.tensor([x + [END]*(w-len(x)) for x in X]), torch.tensor([[1]*len(x) + [0]*(w-len(x)) for x in X])
def heads(X):                                  # log-probabilities at the rows that predict the answer
    ids, mask = pad(X); b = m.get_base_model(); h = b.model(input_ids=ids, attention_mask=mask).last_hidden_state; return b.lm_head(torch.cat([h[i, len(x)-k-1:len(x)-1] for i, (x, k) in enumerate(zip(X, n))])).float().log_softmax(-1)
with torch.no_grad(), m.disable_adapter(): want = heads(T)
opt = torch.optim.Adam(P, lr=a.lr); t = time.time()
for k in range(1, a.steps+1):
    L = F.kl_div(heads(C), want, log_target=True, reduction="batchmean"); L.backward(); torch.nn.utils.clip_grad_norm_(P, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if k % a.every == 0: print(k, f"KL {L.item():.4f} {(time.time()-t)/k:.2f} s/step", flush=True)
out = f"{ROOT}/adapters/{a.set}_{a.how}_e2e"; m.save_pretrained(out); print("saved", out)
