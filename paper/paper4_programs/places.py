"""Where things are. WORK: results and memories (PAPER4_WORK, default ./work). SMOLLM2: the model's folder, as made by ../paper3_programs/smollm2/get_model.py. SMALL: the two small models."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; P3 = ROOT / "paper/paper3_programs"; WORK = os.path.abspath(os.environ.get("PAPER4_WORK", "work")) + "/"
SMOLLM2 = os.environ.get("SMOLLM2", str(Path(os.environ.get("PAPER3_WORK", "work")) / "base")); SMALL = {4: P3 / "small_models/base4", 8: Path(__file__).resolve().parent / "base8"}
def small(n):                                  # the small model with n blocks, trained by paper 3's pretrain.py
    from transformers import Qwen3ForCausalLM
    import torch; return Qwen3ForCausalLM.from_pretrained(SMALL[n], dtype=torch.float32).eval()
def common(): os.makedirs(WORK, exist_ok=True); sys.path.insert(0, str(P3 / "small_models")); import common as C; return C
