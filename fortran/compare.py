"""Are two adapter files the same? Largest and typical difference of every matrix, relative to its size. usage: compare.py FOLDER FOLDER"""
import sys

from safetensors.torch import load_file

a, b = (load_file(f"{p}/adapter_model.safetensors") for p in sys.argv[1:3]); assert a.keys() == b.keys() and all(a[k].shape == b[k].shape for k in a), "different matrices"
worst = max(((a[k] - b[k]).norm() / a[k].norm().clamp_min(1e-30)).item() for k in a); total = (sum(((a[k] - b[k]) ** 2).sum() for k in a) / sum((a[k] ** 2).sum() for k in a)).sqrt().item()
print(f"{len(a)} matrices; relative difference of all numbers together {total:.1e}, of the worst matrix {worst:.1e}")
