"""Which blocks did a training change, and how much? For every block the size of the change of its seven matrices, relative to the matrices (Frobenius norms). usage: where_changed.py MODEL_FOLDER NAME=ADAPTER...
ADAPTER: a folder in the format of the PEFT library, or a memory (.pt) of this folder's programs."""
import json, math, re, sys
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file

SEVEN = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def changes(path):
    """block -> matrix -> (U, V): the change is (U V) transposed, as the memories have it; V is None for a full matrix"""
    out = {}
    if path.suffix == ".pt":
        for L, b in enumerate(torch.load(path, map_location="cpu")):
            for n, p in (b if isinstance(b, dict) else {"down_proj": b}).items(): out.setdefault(L, {})[n] = tuple(None if x is None else x.float() for x in p)
        return out
    c = json.loads((path / "adapter_config.json").read_text()); W = load_file(str(path / "adapter_model.safetensors")); s = c["lora_alpha"] / c["r"]
    for k in W:
        if ".lora_A." in k: g = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_A", k); out.setdefault(int(g[1]), {})[g[2]] = (s * W[k].float().T, W[k.replace(".lora_A.", ".lora_B.")].float().T)
    return out


def size(p):                                                # |U V| from two small squares instead of the large product
    U, V = p; return U.norm().item() if V is None else math.sqrt(max(0, ((U.T @ U) * (V @ V.T)).sum().item()))


if __name__ == "__main__":
    folder = Path(sys.argv[1]); own = {}
    for f in folder.glob("*.safetensors"):
        with safe_open(f, "pt") as s:
            for k in s.keys():
                g = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.weight", k)
                if g and g[2] in SEVEN: own.setdefault(int(g[1]), {})[g[2]] = s.get_tensor(k).float().norm().item()
    B = len(own); print("change of the seven matrices in thousandths of their size, by block\n" + "block".ljust(26), " ".join(f"{L + 1:3d}" for L in range(B)), "| first, middle, last third | centre")
    for a in sys.argv[2:]:
        name, path = a.split("=", 1); C = changes(Path(path)); r = [math.sqrt(sum(size(p) ** 2 for p in C.get(L, {}).values()) / sum(x ** 2 for x in own[L].values())) for L in range(B)]
        q = [x * x for x in r]; t = sum(q) or 1; third = [sum(q[i * B // 3:(i + 1) * B // 3]) / t for i in range(3)]
        print(name.ljust(26), " ".join(f"{1000 * x:3.0f}" for x in r), "|", " ".join(f"{100 * x:3.0f}%" for x in third), f"| {sum((L + 1) * x for L, x in enumerate(q)) / t:.1f}")
        m = {n: math.sqrt(sum(size(C[L][n]) ** 2 for L in C if n in C[L]) / t) for n in SEVEN if any(n in C[L] for L in C)} if C else {}; s = sum(v * v for v in m.values()) or 1; print(" " * 26, "by matrix:", ", ".join(f"{n[:-5]} {100 * v * v / s:.0f}%" for n, v in m.items()))
