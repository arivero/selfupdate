"""In which layers does it land what a model was told? `say --learn` changes the last MLP matrix of every layer, and --save writes the change as a module. For every layer: the size of the change against the size of the matrix,
and how many directions hold 90% of it. usage: where_told.py MODEL_FOLDER MODULE_FOLDER ...      (no card needed; reads one matrix of the model for each layer)"""
import glob, re, sys

import torch
from safetensors import safe_open

if __name__ == "__main__":
    W = {}
    for f in sorted(glob.glob(sys.argv[1] + "/*.safetensors")):
        with safe_open(f, "pt") as h:
            for k in h.keys():
                m = re.match(r"model\.layers\.(\d+)\.mlp\.down_proj\.weight$", k)
                if m: W[int(m[1])] = h.get_tensor(k).float().norm().item()
    for folder in sys.argv[2:]:
        R = []
        with safe_open(folder + "/adapter_model.safetensors", "pt") as h:
            for L in range(len(W)):
                A, B = (h.get_tensor(f"base_model.model.model.layers.{L}.mlp.down_proj.lora_{x}.weight").float() for x in "AB")          # rank x in, out x rank; the change is B A
                qa, qb = torch.linalg.qr(A.T)[1], torch.linalg.qr(B)[1]; s = torch.linalg.svdvals(qb @ qa.T).square(); total = s.sum().item()
                R.append((100 * total ** .5 / W[L], int((s.cumsum(0) < .9 * total).sum()) + 1))
        n = len(R); third = [sum(x for x, _ in R[i * n // 3:(i + 1) * n // 3]) / len(R[i * n // 3:(i + 1) * n // 3]) for i in range(3)]; square = [sum(x * x for x, _ in R[i * n // 3:(i + 1) * n // 3]) for i in range(3)]; top = sorted(range(n), key=lambda L: -R[L][0])[:6]
        print(f"{folder}: change of the last MLP matrix by thirds of the {n} layers {', '.join(f'{x:.2f}%' for x in third)}; share of the whole change {', '.join(f'{100 * x / sum(square):.0f}%' for x in square)}; most in the layers " + ", ".join(f"{L + 1} ({R[L][0]:.2f}%)" for L in top))
        print("   by layer:", " ".join(f"{x:.1f}" for x, _ in R)); print("   directions that hold 90%:", " ".join(str(d) for _, d in R))
