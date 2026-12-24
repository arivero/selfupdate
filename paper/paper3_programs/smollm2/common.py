"""Shared by the SmolLM2 programs: folders, the chat layouts of the repository's rag_system and rag_tool modes, greedy answers, and what the judge needs.
PAPER3_WORK names the working folder (default runs/paper3 in this checkout). FAST16=1 speeds up a CPU without a bfloat16 unit, see fast16.py."""
import json, os, re, string, sys, torch
from pathlib import Path
REPO = str(Path(__file__).resolve().parents[3]); ROOT = os.environ.get("PAPER3_WORK", REPO + "/runs/paper3"); BASE = ROOT + "/base"
SQUAD = ROOT + "/squad/dev-v1.1.json"; WIKI = REPO + "/data/eval/wikitext2_val_v1.txt"; CHATS = REPO + "/data/squad/chats_smollm2.txt"
os.makedirs(ROOT + "/sets", exist_ok=True)
if os.environ.get("FAST16"): import fast16
from transformers import AutoModelForCausalLM, AutoTokenizer
tok = AutoTokenizer.from_pretrained(BASE); tok.pad_token = tok.eos_token; tok.padding_side = "left"
SYS = "You are a helpful assistant."; END = tok.convert_tokens_to_ids("<|im_end|>")
PRE = {"system": "\n\nYou remember this text word for word:\n"}
TURN = {"after": "<|im_start|>user\nHere is the text to use for the answer:\n{p}<|im_end|>\n"}
def norm(s):                                   # SQuAD's normalization
    s = "".join(c for c in s.lower() if c not in set(string.punctuation)); return " ".join(re.sub(r"\b(a|an|the)\b", " ", s).split())
def segments(q, p, how):                       # shared prefix, passage part, rest
    tail = "<|im_end|>\n<|im_start|>assistant\n"; user = "<|im_end|>\n<|im_start|>user\n"
    if how == "system": return f"<|im_start|>system\n{SYS}", PRE[how] + p, f"{user}{q}{tail}"
    return f"<|im_start|>system\n{SYS}{user}{q}<|im_end|>\n", TURN[how].format(p=p), "<|im_start|>assistant\n"
enc = lambda s: tok(s, add_special_tokens=False).input_ids
@torch.no_grad()
def generate(model, seqs, n=40, bs=16):        # batched and padded: used to choose questions, never for a published score
    order = sorted(range(len(seqs)), key=lambda i: len(seqs[i])); out = [None]*len(seqs)
    for k in range(0, len(order), bs):
        ix = order[k:k+bs]; w = max(len(seqs[i]) for i in ix); ids = torch.tensor([[END]*(w-len(seqs[i])) + seqs[i] for i in ix]); mask = torch.tensor([[0]*(w-len(seqs[i])) + [1]*len(seqs[i]) for i in ix])
        g = model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=n, do_sample=False, eos_token_id=END, pad_token_id=END)[:, w:].tolist()
        for i, r in zip(ix, g): out[i] = r[:r.index(END)+1] if END in r else r
    return out
def right(refs, text): return any(norm(x) and norm(x) in norm(text) for x in refs)
def closed(q): a, _, c = segments(q, "", "after"); return enc(a) + enc(c)      # the same canonical chat in both layouts
def opened(r, how): return sum((enc(x) for x in segments(r["question"], r["context"], how)), [])
def ordinary(n=16, w=128):
    ids = enc(open(WIKI, encoding="utf-8").read()); ids = ids[int(len(ids)*0.93):]; return torch.tensor([ids[i*w:(i+1)*w] for i in range(n)])
@torch.no_grad()
def logp(m, w): return torch.cat([m(input_ids=p).logits.float().log_softmax(-1) for p in w.split(4)])
def load(adapter=None):
    m = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16)
    if adapter and adapter != "-":
        from peft import PeftModel
        m = PeftModel.from_pretrained(m, adapter)
    return m.eval()
def recorded(name, how, rows):                 # the answers that build_teacher_cache.py recorded for a set
    sys.path.insert(0, REPO + "/src")
    from selfupdate.config import load_config
    from selfupdate.teacher.cache import TeacherCache, resolve_cache_dir
    root, h = resolve_cache_dir(load_config(REPO + "/configs/base.yaml", f"{ROOT}/sets/{name}_{how}.yaml")); c = TeacherCache(root, expect_hash=h)
    return [[int(x) for x in c.answer_ids(f"{i:03d}-{r['id']}")] for i, r in enumerate(rows)]
