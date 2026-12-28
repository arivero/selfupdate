"""How many directions does a lesson use, and how should a small room be shared out? Whole matrices were free to use all of theirs (sweep --dense all). First the median number of directions that hold half and nine tenths of the square of their change, by thirds of the layers.
Then the change is cut to a budget of numbers, with the same rank for every matrix, or shared out so that as much as possible of the change is kept: the owner's idea of more room for the layers that matter.
Every direction of a matrix costs in + out numbers. The best share takes the directions with the largest (singular value)^2 / cost, over all layers and matrices; the square counts either as it is or relative to the size of the matrix.
usage: share_room.py LESSON_FOLDER MODEL_FOLDER OUT_PREFIX RANK...      writes OUT_PREFIX_RANK_even, _best (squares) and _relative, prints what each keeps and how the room is shared,
and writes the ranks to OUT_PREFIX_RANK_best.ranks ... for sweep --ranks. MOST=256: no matrix gets more directions. ONLY_RANKS=1: writes no adapters"""
import glob, json, os, struct, sys
import numpy as np, torch

torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 3))); src, model, prefix, ranks = sys.argv[1], sys.argv[2], sys.argv[3], [int(r) for r in sys.argv[4:]]
MOST = int(os.environ.get("MOST", 10 ** 9))
KINDS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


class File:                                     # one safetensors file, read piece by piece
    def __init__(s, path): s.f = open(path, "rb"); s.n = struct.unpack("<Q", s.f.read(8))[0]; s.h = json.loads(s.f.read(s.n)); s.h.pop("__metadata__", None)
    def get(s, k):
        v = s.h[k]; s.f.seek(8 + s.n + v["data_offsets"][0]); b = bytearray(s.f.read(v["data_offsets"][1] - v["data_offsets"][0])); return torch.frombuffer(b, dtype=dict(F32=torch.float32, BF16=torch.bfloat16)[v["dtype"]]).reshape(v["shape"]).float()


A = File(src + "/adapter_model.safetensors"); W = {k: f for p in sorted(glob.glob(model + "/*.safetensors")) for f in [File(p)] for k in f.h}; c = json.load(open(src + "/adapter_config.json")); scale = c["lora_alpha"] / c["r"]; key = {}
for k in A.h:
    if "lora_A" in k: key[int(k.split("layers.")[1].split(".")[0]), next(i for i, n in enumerate(KINDS) if n in k)] = k
change = lambda x: scale * A.get(key[x].replace("lora_A", "lora_B")) @ A.get(key[x]); S, size, cost = {}, {}, {}
for x in sorted(key):
    D = change(x); G = D @ D.T if D.shape[0] <= D.shape[1] else D.T @ D; S[x] = torch.linalg.eigvalsh(G.double()).flip(0).clamp(min=0).numpy(); size[x] = float(W[w := f"model.layers.{x[0]}.{KINDS[x[1]]}.weight"].get(w).double().square().sum()); cost[x] = sum(D.shape)
total = sum(s.sum() for s in S.values()); parts = {x: S[x].sum() / size[x] for x in S}; N = max(x[0] for x in S) + 1; t = N // 3
for share in (.5, .9):
    a = np.array([[np.searchsorted(np.cumsum(S[L, i]) / S[L, i].sum(), share) + 1 for i in range(7)] for L in range(N)])
    print(f"directions that hold {100 * share:.0f}% of the square, medians for Q K V O GATE UP DOWN in the lower, middle and upper layers:", " | ".join(" ".join(f"{v:.0f}" for v in np.median(q, 0)) for q in (a[:t], a[t:-t], a[-t:])))
print("share of the whole square in the lower, middle and upper layers:", *(f"{100 * sum(S[x].sum() for x in S if lo <= x[0] < hi) / total:.0f}%" for lo, hi in ((0, t), (t, N - t), (N - t, N))))
plans = {}
for r in ranks:
    budget = r * sum(cost.values()); plans[r, "even"] = {x: r for x in S}
    for name, weight in (("best", {x: 1 for x in S}), ("relative", size)):
        worth = np.concatenate([np.where(np.arange(len(S[x])) < MOST, S[x], 0) / weight[x] / cost[x] for x in S]); of = np.concatenate([np.full(len(S[x]), i) for i, x in enumerate(S)]); price = np.concatenate([np.full(len(S[x]), cost[x]) for x in S]); order = np.argsort(-worth, kind="stable"); take = order[np.cumsum(price[order]) <= budget]
        n = np.bincount(of[take], minlength=len(S)); plans[r, name] = {x: max(1, int(n[i])) for i, x in enumerate(S)}
        np.savetxt(f"{prefix}_{r}_{name}.ranks", np.array([[plans[r, name][L, i] for i in range(7)] for L in range(N)]), "%d")
for (r, name), p in plans.items():
    a = np.array([[p[L, i] for i in range(7)] for L in range(N)])
    print(f"rank {r}, {name}: {sum(p[x] * cost[x] for x in S) / 1e6:.1f} million numbers; keeps {100 * sum(S[x][:p[x]].sum() for x in S) / total:.1f}% of the square, {100 * sum(S[x][:p[x]].sum() / size[x] for x in S) / sum(parts.values()):.1f}% relative to the matrices; mean rank of Q K V O GATE UP DOWN in the lower, middle and upper layers:", " | ".join(" ".join(f"{v:.0f}" for v in q.mean(0)) for q in (a[:t], a[t:-t], a[-t:])), flush=True)
if os.environ.get("ONLY_RANKS"): sys.exit()
files = {}
for x in sorted(key):
    U, s, V = torch.linalg.svd(change(x), full_matrices=False)
    for q, p in plans.items():
        n = p[x]; h = s[:n].sqrt(); files.setdefault(q, {})[key[x]] = (h[:, None] * V[:n]).contiguous(); files[q][key[x].replace("lora_A", "lora_B")] = (U[:, :n] * h).contiguous()
for (r, name), T in files.items():
    out = f"{prefix}_{r}_{name}"; os.makedirs(out, exist_ok=True); head, at = {"__metadata__": {"format": "pt"}}, 0
    for k, v in T.items(): head[k] = dict(dtype="F32", shape=list(v.shape), data_offsets=[at, at + 4 * v.numel()]); at += 4 * v.numel()
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8)
    with open(out + "/adapter_model.safetensors", "wb") as f: f.write(struct.pack("<Q", len(h)) + h); [f.write(v.numpy().tobytes()) for v in T.values()]
    json.dump(dict(c, r=r, lora_alpha=r), open(out + "/adapter_config.json", "w")); print("written", out)
