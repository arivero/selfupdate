"""Share of items whose teacher answer comes back exactly under greedy decoding.
Same yardstick for every arm.
usage: run.py score_recitation.py --experiment CFG [--adapter DIR] [--with-passage]"""
import argparse, sys, torch
sys.path.insert(0, "src")
from transformers import AutoModelForCausalLM, AutoTokenizer
from selfupdate.config import load_config
from selfupdate.data.dataset import DistillDataset
from selfupdate.teacher.cache import TeacherCache, resolve_cache_dir

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", required=True)
ap.add_argument("--adapter", help="PEFT checkpoint; omit for the untrained model")
ap.add_argument("--with-passage", action="store_true", help="teacher reference")
args = ap.parse_args()
cfg = load_config("configs/base.yaml", args.experiment)
root, chash = resolve_cache_dir(cfg)
tok = AutoTokenizer.from_pretrained(cfg.model.name)
data = DistillDataset(cfg.data.examples_path, TeacherCache(root, expect_hash=chash),
                      tok, need_layers=[], student_compaction="remove",
                      cache_source_compaction=cfg.cache.source_compaction or cfg.mask.compaction)
model = AutoModelForCausalLM.from_pretrained(cfg.model.name, dtype=torch.bfloat16).to(cfg.model.device)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()
exact = 0
for pair in data.pairs:
    ids, start = ((pair.teacher_ids, pair.t_answer.start) if args.with_passage
                  else (pair.student_ids, pair.s_answer.start))
    want = ids[start:]
    prompt = torch.tensor([ids[:start]], device=cfg.model.device)
    out = model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                         max_new_tokens=len(want), eos_token_id=want[-1], pad_token_id=want[-1])
    exact += out[0, start:].tolist() == want
print(f"exact {exact}/{len(data.pairs)} = {exact / len(data.pairs):.4f}")
