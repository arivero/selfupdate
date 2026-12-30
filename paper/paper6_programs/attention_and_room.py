"""Does a layer that attends more to the text need more room? Qwen3-0.6B, 28 layers: the attention to the text and the part that is missing without it (paper5_data/attends_Qwen3-0.6B.json, measured with other texts) against what lessons used and gained in each layer (paper6_data/attention_and_room.json).
Rank correlations over the layers; in brackets with the depth held constant. Chance alone goes beyond 0.37 in 1 case of 20.   usage: attention_and_room.py"""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent.parent; a = json.load(open(D / "paper5_data/attends_Qwen3-0.6B.json")); b = json.load(open(D / "paper6_data/attention_and_room.json")); depth = np.arange(28.)
rank = lambda x: np.array([(x < v).sum() + ((x == v).sum() + 1) / 2 for v in np.asarray(x, float)]); r = lambda x, y: np.corrcoef(rank(np.asarray(x, float)), rank(np.asarray(y, float)))[0, 1]
held = lambda x, y: (r(x, y) - r(x, depth) * r(y, depth)) / np.sqrt((1 - r(x, depth) ** 2) * (1 - r(y, depth) ** 2)); left = {k: np.array(v) for k, v in b["error_left"].items()}


def show(name, y): print(f"{name:66s} attention {r(a['share'], y):+.2f} ({held(a['share'], y):+.2f})   missing {r(a['missing'], y):+.2f} ({held(a['missing'], y):+.2f})   depth {r(depth, y):+.2f}")


for k, v in left.items(): print(f"{k:>4s} directions: {b['recited'][k]} of {b['texts']} texts recited, error behind the last layer {v[-1]:.4f}")
print(f"attention against missing {r(a['share'], a['missing']):+.2f}"); show("error saved by 256 directions in place of 64", left["64"] - left["256"])
for n, l in b["whole_matrices"].items():
    c, d = np.array(l["change"]), np.array(l["directions_90"]); show(f"{n}: change of the attention's matrices", np.sqrt((c[:, :4] ** 2).mean(1))); show(f"{n}: change of the MLP", np.sqrt((c[:, 4:] ** 2).mean(1))); show(f"{n}: directions for 90% of the change", d.mean(1))
