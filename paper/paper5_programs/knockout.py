"""Where does an untouched model hold what it knows of a text? The MLP of one block at a time says only its mean over the text, and we measure how much worse the model then guesses the text.
A block that hurts one text much more than another holds something about that text. usage: knockout.py MODEL_FOLDER [cpu]
Texts of equal length: Quijote I (famous), Quijote IX (less famous), Machado's La tierra de Alvargonzalez (rare in training data), and English prose. Writes knockout.jsonl into the work folder."""
import json, os, re, sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]; WORK = Path(os.environ.get("PAPER5_WORK", ".")); LONG, MANY = 256, 12      # windows of a text, and how many
if __name__ == "__main__":
    folder = sys.argv[1]; dev = "cpu" if "cpu" in sys.argv[2:] else "cuda"; tok = AutoTokenizer.from_pretrained(folder); model = AutoModelForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).to(dev).eval(); layers = model.model.layers
    book = (ROOT / "data/quijote/pg2000.txt").read_text(encoding="utf-8"); first = book[book.index("En un lugar de la Mancha"):]
    T = {"Quijote I": first[:first.index("Capítulo II")], "Quijote IX": (ROOT / "data/quijote/capitulo_ix.txt").read_text(encoding="utf-8"), "Machado": re.sub(r"(?m)^#.*$", "", (ROOT / "data/poem/raw.txt").read_text(encoding="utf-8")), "prose": (ROOT / "data/eval/wikitext2_val_v1.txt").read_text(encoding="utf-8")[-40000:]}
    X = {}
    for k, t in T.items():
        ids = tok(" ".join(t.split())).input_ids; n = min(MANY, len(ids) // LONG); X[k] = torch.tensor([ids[i * LONG:(i + 1) * LONG] for i in range(n)], device=dev)
    state = dict(out=-1, mean=None, keep=None)

    def hook(L):
        def f(mod, inp, out):
            y = out[0] if isinstance(out, tuple) else out
            if state["keep"] is not None: state["keep"][L] = y.float().mean((0, 1))
            if state["out"] == L:
                y = state["mean"][L].to(y.dtype).expand_as(y); return (y,) + out[1:] if isinstance(out, tuple) else y
        return f
    for L, b in enumerate(layers): b.mlp.register_forward_hook(hook(L))

    @torch.no_grad()
    def loss(x):
        s, hit, n = 0., 0, 0
        for part in x.split(4):
            h = model.model(input_ids=part).last_hidden_state[:, :-1]
            for a, b in zip(h.split(64, 1), part[:, 1:].split(64, 1)):
                z = model.lm_head(a).float(); s += torch.nn.functional.cross_entropy(z.flatten(0, 1), b.flatten(), reduction="sum").item(); hit += (z.argmax(-1) == b).sum().item(); n += b.numel()
        return s / n, hit / n
    D, base = {}, {}
    for k, x in X.items():
        state.update(out=-1, keep={}); base[k] = loss(x[:4]) if len(x) < 4 else loss(x); state["mean"] = state["keep"]; state["keep"] = None; D[k] = []
        for L in range(len(layers)): state["out"] = L; D[k].append(loss(x)[0] - base[k][0])
        state["out"] = -1; print(f"{Path(folder).name}: {k:10s} loss {base[k][0]:.3f}, guessed {100 * base[k][1]:.1f}% of {x.numel()} tokens; most harm by block", ", ".join(f"{L + 1} (+{D[k][L]:.2f})" for L in sorted(range(len(layers)), key=lambda L: -D[k][L])[:6]), flush=True)
    row = dict(model=Path(folder).name, base={k: [round(v, 4) for v in b] for k, b in base.items()}, harm={k: [round(v, 4) for v in d] for k, d in D.items()})
    with open(WORK / "knockout.jsonl", "a") as f: f.write(json.dumps(row) + "\n")
    a, b = D["Quijote I"], D["Machado"]; print("KNOCKOUT", row["model"], "| Quijote I minus Machado, by block:", " ".join(f"{L + 1}:{a[L] - b[L]:+.2f}" for L in range(len(a))))
