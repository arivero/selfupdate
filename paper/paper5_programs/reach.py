"""What does each block fetch from a text in the prompt? No training. Every block gets the teacher's own states, but only at the rows that the student sees, and its output is compared with the teacher's. What is missing there is what
the block took from the passage: exactly what block-by-block teaching has to write into it. usage: reach.py MODEL_FOLDER [N passages] [FILLER tokens between the passage and the request, visible to both]"""
import json, os, re, sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_grad_enabled(False); folder, N, far = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8, int(sys.argv[3]) if len(sys.argv) > 3 else 0; dev = os.environ.get("PAPER5_DEVICE", "cpu")
tok = AutoTokenizer.from_pretrained(folder); model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).to(dev).eval(); cfg = model.config.get_text_config()
layers = max((m for m in model.modules() if isinstance(m, torch.nn.ModuleList) and len(m) == cfg.num_hidden_layers), key=len); kinds = getattr(cfg, "layer_types", None) or ["full_attention"] * len(layers); gemma = "gemma" in cfg.model_type
ids = lambda s: tok(s, add_special_tokens=False).input_ids
if gemma:
    head = [tok.bos_token_id] + ids("<start_of_turn>user\n"); ask = lambda q: ids(f"\n\n{q}<end_of_turn>\n<start_of_turn>model\n"); again = lambda q: ids(f"<end_of_turn>\n<start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"); end = ids("<end_of_turn>")
else:
    head = ids("<|im_start|>system\nYou are a helpful assistant."); ask = again = lambda q: ids(f"<|im_end|>\n<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"); end = ids("<|im_end|>")
P = [json.loads(x) for x in open(os.environ["REACH_TEXTS"], encoding="utf-8")]; other = ids("\n\nSomething else:\n" + " ".join(p["text"] for p in P[200:230]))[:far]


def prompts(p):
    """Teacher's ids, rows that the student sees, and where the answer starts. The passage and three finished recitations are the hidden part; a filler stays visible."""
    q, r, x = ask(p["key"]), again(p["key"]), ids(p["text"]); hidden = ids(f"\n\nText:\n{p['text']}") + q + x + (r + x) * 2 + (ids("<end_of_turn>\n<start_of_turn>user\n") if gemma else ids("<|im_end|>\n<|im_start|>user\n") if far else [])
    tail = other + (r if not far else q) + x + end; tail = tail if far or not gemma else other + r + x + end; full = head + hidden + tail
    return full, list(range(len(head))) + list(range(len(head) + len(hidden), len(full))), len(full) - len(x) - len(end)


missing, exact, sizes = torch.zeros(len(layers)).double(), 0, []
for p in P[:N]:
    full, seen, start = prompts(p); store, calls = [None] * (len(layers) + 1), [None] * len(layers)
    hooks = [l.register_forward_hook(lambda m, a, k, o, i=i: (store.__setitem__(i, (a[0] if a else k["hidden_states"])[0]), store.__setitem__(i + 1, (o[0] if isinstance(o, tuple) else o).reshape(-1, cfg.hidden_size))) and None, with_kwargs=True) for i, l in enumerate(layers)]
    out = model(input_ids=torch.tensor([full], device=dev), use_cache=False).logits[0, start - 1:-1].argmax(-1).tolist(); [h.remove() for h in hooks]; exact += out == full[start:]
    hooks = [l.register_forward_pre_hook(lambda m, a, k, i=i: calls.__setitem__(i, (a[1:], k)), with_kwargs=True) for i, l in enumerate(layers)]; model(input_ids=torch.tensor([[full[i] for i in seen]], device=dev), use_cache=False); [h.remove() for h in hooks]
    rows = torch.tensor(seen, device=dev); answer = slice(len(seen) - (len(full) - start) - 1, len(seen) - 1); sizes.append(len(full))
    for i, l in enumerate(layers):
        a, k = calls[i]; k = {x: y for x, y in k.items() if x != "hidden_states"}; o = l(store[i][rows][None], *a, **k); o = (o[0] if isinstance(o, tuple) else o).reshape(-1, cfg.hidden_size)[answer]; y = store[i + 1][rows][answer]
        missing[i] += (((o - y).square().mean(-1) / y.square().mean(-1)).mean() / N).item()
wide = torch.tensor([k == "full_attention" for k in kinds]); s = missing.sum()
print(f"{Path(folder).name}: {N} passages, prompts of {min(sizes)} to {max(sizes)} tokens, {len(other)} tokens of filler; the teacher recites {exact}"); print(" ".join(f"{i + 1}{'*' if w else ''}:{m:.4f}" for i, (m, w) in enumerate(zip(missing.tolist(), wide.tolist()))), " (* full attention)")
if 0 < wide.sum() < len(wide): print(f"blocks with full attention: {int(wide.sum())} of {len(wide)}, {100 * missing[wide].sum() / s:.0f}% of all that is fetched; mean {missing[wide].mean():.4f} against {missing[~wide].mean():.4f} in the others")
