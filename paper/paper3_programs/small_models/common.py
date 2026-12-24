"""Small competent teacher for testing the learning laws: a Qwen3-architecture model that can recite a fact
from a passage in context, and knows a different set of facts closed-book."""
import json, math, os, random, sys, torch, torch.nn.functional as F
from pathlib import Path
HERE = str(Path(__file__).resolve().parent); REPO = str(Path(__file__).resolve().parents[3])
from transformers import Qwen3Config, Qwen3ForCausalLM
PAD, EOS, SYS, LB, RB, Q, EQ, COL, SEP, SYS2 = range(10)
C0, NC = 10, 64                     # content tokens
VOCAB = C0 + NC
KEY, VAL, M = 3, 6, 4               # key length, value length, facts per passage
PREFIX = [SYS, SYS2]
def config(layers=4, d=128, mlp=256):
    return Qwen3Config(vocab_size=VOCAB, hidden_size=d, intermediate_size=mlp, num_hidden_layers=layers,
        num_attention_heads=4, num_key_value_heads=4, head_dim=d//4, max_position_embeddings=256,
        pad_token_id=PAD, eos_token_id=EOS, bos_token_id=SYS, tie_word_embeddings=False,
        layer_types=["full_attention"]*layers, attn_implementation="sdpa")
def random_facts(n, rng, avoid=()):
    seen, out = set(avoid), []
    while len(out) < n:
        k = tuple(rng.randrange(C0, C0+NC) for _ in range(KEY))
        if k in seen: continue
        seen.add(k); out.append((k, tuple(rng.randrange(C0, C0+NC) for _ in range(VAL))))
    return out
def facts_tensor(n, gen):
    return torch.randint(C0, C0+NC, (n, KEY+VAL), generator=gen)
def segments(fact, passage_facts):
    """prefix | privileged passage | question | answer, as in masking.py (rag_system layout)."""
    priv = [LB]
    for k, v in passage_facts: priv += [*k, *v, SEP]
    priv += [RB]
    return PREFIX, priv, [Q, *fact[0]], [*fact[1], EOS]
P0 = len(PREFIX); PLEN = 2 + M*(KEY+VAL+1); P1 = P0 + PLEN     # passage slots [P0,P1)
MID = KEY + 1; A0 = P1 + MID; T = A0 + VAL + 1                   # answer tokens [A0,T)
@torch.no_grad()
def greedy(model, prompts, steps):
    ids = prompts
    for _ in range(steps):
        ids = torch.cat([ids, model(input_ids=ids, use_cache=False).logits[:, -1].argmax(-1, keepdim=True)], 1)
    return ids[:, prompts.shape[1]:]
def score(gen, target):
    ok = gen == target
    pref = ok.int().cumprod(1).sum(1)
    return dict(exact=round(ok.all(1).float().mean().item(),3), prefix=round(pref.float().mean().item()/target.shape[1],3),
                first=round(ok[:,0].float().mean().item(),3))
KNOWN = random_facts(256, random.Random(0))                       # the facts that every small model knows from pretraining
ch = lambda i: chr(0x4E00 + i); txt = lambda ids: "".join(ch(i) for i in ids)
def tokenizer():                                                  # one Chinese character per token, so that the repository's text formats work
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    raw = Tokenizer(models.WordLevel({ch(i): i for i in range(VOCAB)}, unk_token=ch(PAD)))
    raw.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated"); raw.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(tokenizer_object=raw, unk_token=ch(PAD), pad_token=ch(PAD), eos_token=ch(EOS))
def items(n, seed):                                               # n invented facts, each with a passage of four facts
    rng = random.Random(seed); facts = random_facts(n, rng, avoid=[k for k, _ in KNOWN])
    for f in facts: ps = rng.sample([g for g in facts if g is not f], M-1) + [f]; rng.shuffle(ps); yield segments(f, ps)
