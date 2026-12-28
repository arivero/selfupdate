"""One student from the layers of several lessons. Lessons in which every layer learns on states that are known beforehand (sweep --inputs teacher, or --between with an earlier student) are independent of each other, so their layers can be put together.
usage: paste_layers.py OUT 1-8=FOLDER 9-28=FOLDER ...      layers counted from 1; the folders are those of sweep, with the same rank and strength"""
import json, os, struct, sys


def head_of(f): n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); h.pop("__metadata__", None); return h, 8 + n


if __name__ == "__main__":
    out, parts = sys.argv[1], []
    for a in sys.argv[2:]: span, folder = a.split("=", 1); lo, hi = map(int, span.split("-")); f = open(f"{folder}/adapter_model.safetensors", "rb"); parts.append((range(lo, hi + 1), f, *head_of(f), json.load(open(f"{folder}/adapter_config.json"))))
    strength = {(c["r"], c["lora_alpha"], bool(c.get("rank_pattern"))) for *_, c in parts}; assert len(strength) == 1, f"different ranks or strengths: {strength}"
    names = {k: (f, h[k], base) for span, f, h, base, _ in parts for k in h if int(k.split("layers.")[1].split(".")[0]) + 1 in span}; layers = sorted({int(k.split("layers.")[1].split(".")[0]) for k in names}); assert len(layers) == sum(len(span) for span, *_ in parts), "a layer is named twice or missing"
    new, at = {"__metadata__": {"format": "pt"}}, 0; order = sorted(names, key=lambda k: (int(k.split("layers.")[1].split(".")[0]), k))
    for k in order: a, b = names[k][1]["data_offsets"]; new[k] = dict(names[k][1], data_offsets=[at, at + b - a]); at += b - a
    h = json.dumps(new).encode(); h += b" " * (-len(h) % 8); os.makedirs(out, exist_ok=True)
    with open(f"{out}/adapter_model.safetensors", "wb") as g:
        g.write(struct.pack("<Q", len(h)) + h)
        for k in order:
            f, v, base = names[k]; f.seek(base + v["data_offsets"][0]); left = v["data_offsets"][1] - v["data_offsets"][0]
            while left: b = f.read(min(left, 1 << 24)); g.write(b); left -= len(b)
    json.dump(dict(parts[0][4], layers_to_transform=layers), open(f"{out}/adapter_config.json", "w"), indent=2); print(out, f"{len(layers)} layers, {at * 1e-9:.2f} GB")
