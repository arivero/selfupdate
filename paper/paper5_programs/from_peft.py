"""An adapter of the repository's trainer as a memory for damage.py. usage: from_peft.py MODEL NAME CHECKPOINT_FOLDER"""
import re, sys
from safetensors.torch import load_file
from bigmem import *

model, name, folder = sys.argv[1:4]; net = Net(model); cfg = json.loads((Path(folder) / "adapter_config.json").read_text()); scale = cfg["lora_alpha"] / cfg["r"]; W = load_file(str(Path(folder) / "adapter_model.safetensors")); mem = [{} for _ in range(net.n)]
for k in W:
    if ".lora_A." in k:
        g = re.search(r"layers\.(\d+)\.(?:self_attn|mlp)\.(\w+)\.lora_A", k); mem[int(g[1])][g[2]] = (scale * W[k].float().T, W[k.replace(".lora_A.", ".lora_B.")].float().T)
save_memory(WORK / "mem" / model / f"{name}.pt", mem); print(name, "rank", cfg["r"], "scale", scale, "matrices", sorted(mem[0]), "blocks", sum(bool(m) for m in mem))
