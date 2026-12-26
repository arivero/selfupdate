"""Memories beside the weights must do what the same memories do inside them. Two random adapters with different ranks, strengths
and matrices are put on a model in all ways, and the answers must be the same. usage: modules.py MODEL_FOLDER [SAY]"""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

SAY = sys.argv[2] if len(sys.argv) > 2 else str(Path(__file__).resolve().parents[1] / "say")
MODEL = Path(sys.argv[1]); C = json.loads((MODEL / "config.json").read_text()); H, M = C["hidden_size"], C["intermediate_size"]
D = C.get("head_dim") or H // C["num_attention_heads"]; Q, G = D * C["num_attention_heads"], D * C["num_key_value_heads"]
SIZE = {"self_attn.q_proj": (H, Q), "self_attn.k_proj": (H, G), "self_attn.v_proj": (H, G), "self_attn.o_proj": (Q, H), "mlp.gate_proj": (H, M), "mlp.up_proj": (H, M), "mlp.down_proj": (M, H)}


def adapter(folder, rng, rank, alpha, blocks, matrices, size):
    folder.mkdir(); head, data, at = {}, [], 0
    for L in blocks:
        for m in matrices:
            for side, shape in (("A", (rank, SIZE[m][0])), ("B", (SIZE[m][1], rank))):
                x = (size * rng.standard_normal(shape) / np.sqrt(rank)).astype(np.float32); data.append(x.tobytes())
                head[f"base_model.model.model.layers.{L}.{m}.lora_{side}.weight"] = dict(dtype="F32", shape=shape, data_offsets=[at, at + x.nbytes]); at += x.nbytes
    h = json.dumps(head).encode(); h += b" " * (-len(h) % 8)
    (folder / "adapter_model.safetensors").write_bytes(len(h).to_bytes(8, "little") + h + b"".join(data))
    (folder / "adapter_config.json").write_text(json.dumps(dict(r=rank, lora_alpha=alpha)))


if __name__ == "__main__":
    rng = np.random.default_rng(1); names = list(SIZE)
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); adapter(t / "a", rng, 8, 12, range(2, 9), names, 0.3); adapter(t / "b", rng, 5, 5, range(6, 14), names[2:6], 0.4)
        asked = ["What is the capital of France?", "Write two sentences about the sea.", "Count from one to ten."]
        say = lambda *how: subprocess.run([SAY, MODEL, *how, "--limit", "24", "--room", "200", *asked], capture_output=True, text=True, errors="replace", check=True).stdout
        none, a, b = say(), say("--memory", t / "a"), say("--memory", t / "b")
        both = [say(*how) for how in (("--memory", t / "a", "--module", t / "b"), ("--memory", t / "b", "--module", t / "a"), ("--module", t / "a", "--module", t / "b"), ("--module", t / "b", "--module", t / "a"))]
        good = dict(each_matters=len({none, a, b, both[0]}) == 4, one=say("--module", t / "a") == a and say("--module", t / "b") == b, two=len(set(both)) == 1)
    print(good, "PASS" if all(good.values()) else "FAIL"); print("   both on:", both[0].split("\n")[0][:110]); sys.exit(int(not all(good.values())))
