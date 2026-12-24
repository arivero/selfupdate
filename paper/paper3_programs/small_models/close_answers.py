"""Write the same items with the teacher's recorded answers filled in, for the end-to-end control on the classic_kd branch.
usage: run.py close_answers.py --experiment CFG --out FILE.jsonl"""
import argparse, json, sys
sys.path.insert(0, "src")
from transformers import AutoTokenizer
from selfupdate.config import load_config
from selfupdate.teacher.cache import TeacherCache, resolve_cache_dir

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", required=True)
ap.add_argument("--out", required=True)
args = ap.parse_args()
cfg = load_config("configs/base.yaml", args.experiment)
root, chash = resolve_cache_dir(cfg)
cache, tok = TeacherCache(root, expect_hash=chash), AutoTokenizer.from_pretrained(cfg.model.name)
rows, changed = [], []
for line in open(cfg.data.examples_path, encoding="utf-8"):
    row = json.loads(line)
    ids = list(cache.answer_ids(row["example_id"]))
    row["answer"] = tok.decode(ids, skip_special_tokens=False)
    row["answer_text"] = tok.decode(ids[:-1], skip_special_tokens=True)
    if tok.encode(row["answer"], add_special_tokens=False) != ids:
        changed.append(row["example_id"])
    rows.append(row)
with open(args.out, "w", encoding="utf-8") as out:
    out.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
print(f"{len(rows)} items written; {len(changed)} do not re-tokenize to the recorded ids: {changed[:5]}")
