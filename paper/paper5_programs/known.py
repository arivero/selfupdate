"""How much of a text does an untouched model know already? It reads the text as plain text and guesses every next token. Famous texts are guessed far better than unknown ones in the same language. usage: known.py MODEL_FOLDER TEXT.txt..."""
import os, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
torch.set_grad_enabled(False); dev = os.environ.get("PAPER5_DEVICE", "cpu"); tok = AutoTokenizer.from_pretrained(sys.argv[1]); model = AutoModelForCausalLM.from_pretrained(sys.argv[1], dtype=torch.bfloat16 if os.environ.get("KNOWN_16") else torch.float32).to(dev).eval()
for f in sys.argv[2:]:
    ids = tok(Path(f).read_text(encoding="utf-8"), add_special_tokens=False).input_ids[:3000]; hit, loss, n = 0, 0.0, 0
    h = model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0]
    for i in range(200, len(ids) - 1, 256):                    # the first 200 tokens only set the scene
        lp = model.lm_head(h[i:min(i + 256, len(ids) - 1)]).float().log_softmax(-1); y = torch.tensor(ids[i + 1:i + 1 + len(lp)], device=dev); hit += (lp.argmax(-1) == y).sum().item(); loss -= lp.gather(1, y[:, None]).sum().item(); n += len(y)
    print(f"{Path(sys.argv[1]).name:24s} {Path(f).name:32s} {n} tokens: guessed {100 * hit / n:.1f}%, loss {loss / n:.2f}", flush=True)
