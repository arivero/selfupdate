"""Is the change of a lesson in the attention or in the MLP? For each kind of matrix, over all layers: |change| / |weights|, and its share of the whole change. parts.py MODEL_FOLDER ADAPTERS ..."""
import glob, json, math, re, sys
from safetensors import safe_open
N = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"); W, size = {}, {}
for f in glob.glob(sys.argv[1] + "/*.safetensors"):
    with safe_open(f, "pt") as h:
        for k in h.keys():
            m = re.match(r"model\.layers\.(\d+)\.(\w+\.\w+_proj)\.weight$", k)
            if m: x = h.get_tensor(k); W[int(m[1]), m[2]] = x.float().square().sum().item(); size[m[2]] = x.numel()
n = 1 + max(L for L, _ in W); print("numbers in one layer: attention %.2f million, MLP %.2f million" % (sum(size[k] for k in N[:4]) / 1e6, sum(size[k] for k in N[4:]) / 1e6))
for a in sys.argv[2:]:
    c = json.load(open(a + "/adapter_config.json")); s = c["lora_alpha"] / c["r"]; D = {}
    with safe_open(a + "/adapter_model.safetensors", "pt") as h:
        have = set(h.keys())
        for (L, k) in W:
            key = f"base_model.model.model.layers.{L}.{k}"
            if key + ".lora_A.weight" in have: A, B = h.get_tensor(key + ".lora_A.weight").double(), h.get_tensor(key + ".lora_B.weight").double(); D[L, k] = s * s * ((A @ A.T) * (B.T @ B)).sum().item()
    T = sorted({L for L, _ in D}); tot = sum(D.values()); rel = lambda ks, Ls: math.sqrt(sum(D[L, k] for L in Ls for k in ks) / sum(W[L, k] for L in Ls for k in ks)); share = lambda ks, Ls: 100 * sum(D[L, k] for L in Ls for k in ks) / sum(D[L, k] for L in Ls for k in N)
    low, high = [L for L in T if L < n // 2], [L for L in T if L >= n // 2]
    print(f"{a.split('/')[-1]}: relative change attention {100 * rel(N[:4], T):.1f}%, MLP {100 * rel(N[4:], T):.1f}%; attention's share of the whole change {share(N[:4], T):.0f}%" + (f" (lower half {share(N[:4], low):.0f}%, upper half {share(N[:4], high):.0f}%)" if low and high else ""))
    print("   each matrix, relative: " + ", ".join(f"{k.split('.')[1].split('_')[0]} {100 * rel((k,), T):.0f}%" for k in N) + "; share: " + ", ".join(f"{k.split('.')[1].split('_')[0]} {share((k,), T):.0f}%" for k in N))
