"""Which part of a memory holds the text? Copies of an adapter folder in which chosen parts are switched off (their matrix B is zero), to be measured with `sweep --method measure --memory FOLDER`.
usage: cut_experts.py RUN_FOLDER EXPERTS.json OUT_FOLDER [NAME,NAME...]        EXPERTS.json: from which_experts.py for the same run; NAME: only these cuts, for a memory of which many copies would fill the disk
Writes OUT_FOLDER/NAME/ for every cut and OUT_FOLDER/cuts.tsv: name, experts switched off in each layer, share of the squared change that is lost, share of visits x change that is lost.
  whole            nothing is switched off
  no_experts, no_attention      all experts, or all attention matrices
  no_quiet, no_busy             in each layer the half of the experts that ordinary text visits least, or most
  no_work_K                     in each layer the K experts with the largest visits x change
  no_chance_K_S                 K others by chance, dealt with seed S among those that the text visits
  no_visits_K                   K others that the text visits as often, all together, as the K of no_work_K (the nearest in visits, then single exchanges); proposed by GPT-6.3-Astra, because experts taken by chance may have far fewer visits
  no_layers_A-B                 the experts of these layers
  only_work_K                   in each layer all experts but the K with the largest visits x change; the attention stays
  nothing                       everything: what the model knows without the memory"""
import json, random, shutil, struct, sys
from pathlib import Path

run, info, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3]); E, rows = info["experts"], info["layers"]; N = len(rows); file = (run / "adapter_model.safetensors").read_bytes()
n = struct.unpack("<Q", file[:8])[0]; H = {k: v for k, v in json.loads(file[8:8 + n]).items() if k != "__metadata__"}
work = [[t * c for t, c in zip(x["text"], x["per_expert"])] for x in rows]; order = lambda v: sorted(range(E), key=lambda e: v[e])
some = {"whole": {}, "no_experts": {L: range(E) for L in range(N)}, "no_attention": {}, "no_quiet": {L: order(rows[L]["plain"])[:E // 2] for L in range(N)}, "no_busy": {L: order(rows[L]["plain"])[E // 2:] for L in range(N)}}
for K in (max(1, E // 16), E // 8, E // 4):
    some[f"no_work_{K}"] = {L: order(work[L])[-K:] for L in range(N)}
    for S in (1, 2):
        r = random.Random(S); some[f"no_chance_{K}_{S}"] = {L: r.sample(p, min(K, len(p))) for L in range(N) for p in [[e for e in order(work[L])[:-K] if rows[L]["text"][e]]]}
def as_often(L, K):                                     # K experts beside the K with the most work, with nearly the same number of visits together
    t = rows[L]["text"]; top = order(work[L])[-K:]; free = [e for e in range(E) if e not in top and t[e]]; got = []; want = sum(t[e] for e in top)
    for e in sorted(top, key=lambda e: -t[e]): got.append(min((f for f in free if f not in got), key=lambda f: (abs(t[f] - t[e]), work[L][f])))
    while True:
        gap = lambda off, on: abs(sum(t[e] for e in got) - t[off] + t[on] - want); best = min(((gap(a, b), a, b) for a in got for b in free if b not in got), default=None)
        if not best or best[0] >= abs(sum(t[e] for e in got) - want): return got
        got[got.index(best[1])] = best[2]
for K in (max(1, E // 16), E // 8): some[f"no_visits_{K}"] = {L: as_often(L, K) for L in range(N)}
q = -(-N // 4)
for a in range(0, N, q): some[f"no_layers_{a + 1}-{min(a + q, N)}"] = {L: range(E) for L in range(a, min(a + q, N))}
for K in (E // 8, E // 4, E // 2): some[f"only_work_{K}"] = {L: order(work[L])[:-K] for L in range(N)}
some["nothing"] = {L: range(E) for L in range(N)}
if len(sys.argv) > 4: some = {k: some[k] for k in sys.argv[4].split(",")}
out.mkdir(parents=True, exist_ok=True); table = ["cut\texperts_off_in_a_layer\tchange_lost\twork_lost"]; total = sum(x["attention"] + x["experts"] for x in rows); all_work = sum(map(sum, work))
for name, off in some.items():
    data = bytearray(file); off = {L: set(v) for L, v in off.items()}; hit = 0
    for k, h in H.items():
        p = k.split("."); L = int(p[p.index("layers") + 1]); e = int(p[p.index("experts") + 1]) if "experts" in p else None
        if ".lora_B." in k and ((e is None and name in ("no_attention", "nothing")) or (e is not None and e in off.get(L, ()))): a, b = h["data_offsets"]; data[8 + n + a:8 + n + b] = bytes(b - a); hit += 1
    d = out / name; d.mkdir(exist_ok=True); (d / "adapter_model.safetensors").write_bytes(data); shutil.copy(run / "adapter_config.json", d)
    lost = (sum(x["attention"] for x in rows) if name in ("no_attention", "nothing") else 0) + sum(rows[L]["per_expert"][e] for L, v in off.items() for e in v); w = sum(work[L][e] for L, v in off.items() for e in v)
    table.append(f"{name}\t{max(map(len, off.values()), default=0)}\t{lost / total:.4f}\t{w / all_work:.4f}"); print(table[-1], "| matrices set to zero:", hit)
(out / "cuts.tsv").write_text("\n".join(table) + "\n")
