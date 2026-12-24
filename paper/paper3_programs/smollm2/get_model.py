"""Fetch what the SmolLM2 programs read: SmolLM2-135M-Instruct from the Python package llm-smollm2 (a 4-bit GGUF, expanded to a normal model folder) and the SQuAD 1.1 development set.
Needs `pip install gguf`. If you can reach Hugging Face, point PAPER3_WORK/base at HuggingFaceTB/SmolLM2-135M-Instruct instead: the full weights read better, and the numbers will differ."""
import hashlib, os, subprocess, sys, urllib.request, zipfile
from pathlib import Path
import torch; from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = Path(os.environ.get("PAPER3_WORK", Path(__file__).resolve().parents[3]/"runs/paper3")); (ROOT/"squad").mkdir(parents=True, exist_ok=True); (ROOT/"gguf").mkdir(exist_ok=True)
subprocess.run([sys.executable, "-m", "pip", "download", "-q", "--no-deps", "-d", str(ROOT/"gguf"), "llm-smollm2==0.1.2"], check=True)
z = zipfile.ZipFile(next((ROOT/"gguf").glob("llm_smollm2*.whl"))); name = next(n for n in z.namelist() if n.endswith(".gguf")); (ROOT/"gguf/model.gguf").write_bytes(z.read(name))
have = hashlib.sha256((ROOT/"gguf/model.gguf").read_bytes()).hexdigest(); assert have.startswith("b179c952"), have
m = AutoModelForCausalLM.from_pretrained(ROOT/"gguf", gguf_file="model.gguf", dtype=torch.float32); m.save_pretrained(ROOT/"base")
AutoTokenizer.from_pretrained(ROOT/"gguf", gguf_file="model.gguf").save_pretrained(ROOT/"base")
urllib.request.urlretrieve("https://raw.githubusercontent.com/rajpurkar/SQuAD-explorer/master/dataset/dev-v1.1.json", ROOT/"squad/dev-v1.1.json")
print("model in", ROOT/"base", "| SQuAD sha256", hashlib.sha256((ROOT/"squad/dev-v1.1.json").read_bytes()).hexdigest()[:12])
