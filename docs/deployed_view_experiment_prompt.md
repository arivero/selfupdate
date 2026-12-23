# Task: does block-local training recite once it trains what deployment computes?

You are an engineer-researcher with a shell, one GPU, and this checkout of
https://github.com/arivero/selfupdate: branch `lwteacher` at `0258616` plus the
change under test. Run one controlled experiment and report it. Do not redesign
the method.

## 1. What is being tested

Pipeline v4.6 trains every decoder block L on its own. The input is the
teacher's state h[L-1], the target is the teacher's state h[L]. The teacher is
the same model reading a passage. The student must answer without the passage.
No gradient crosses a block.

Earlier v4.6 campaigns recited nothing. Three suspected causes:

1. Only the answer tokens were in the loss. They read the keys and values of
   the system and question tokens. In training those came from the teacher,
   which had read the passage. In deployment the student computes them itself,
   and nothing had trained it to. The token that predicts the first answer
   token was not trained either.
2. Training kept the passage's slots and positions. Deployment removes them.
3. SGD at 3e-6 to 3e-5 left roughly 65-95% of the local loss in place.

Hypothesis: with every token except the passage in the loss, the deployed
prompt as the student's sequence, and Adam at a normal LoRA rate, v4.6 recites
without the passage about as well as end-to-end distillation of the same LoRA.

Evidence so far is from small models only (4 and 8 layers, 48 invented facts):

| arm | exact recitation, passage removed |
|---|---|
| untrained | 0% |
| both changes | 90-98% (4 layers), 100% (8 layers) |
| passage removed, but only answer tokens in the loss | 2% |
| all tokens in the loss, but passage slots kept | 0-10% |
| end-to-end control | 94-100% |

Recitation stayed at 0 until about 14% of the starting local loss was left and
passed 90% at about 5%. Nothing has been run on a pretrained model. Do not
assume that it will work.

## 2. Rules

1. Read `AGENTS.md` first and follow it. If it conflicts with this prompt, stop
   and ask.
2. Work on a new local branch. Commit locally. Do not push, open a pull request
   or post anything unless asked.
3. On this branch no loss may use output logits or reference text, and no
   gradient may cross a block. The end-to-end control lives on the sibling
   branch `classic_kd`, never here.
4. Do not change defaults. Put every setting in the run's own YAML.
5. Do not change data, prompts, metrics or the thresholds in section 6 after
   seeing a result.
6. Every number you report must name its file, row kind and epoch. Never
   estimate or fill in a number. If a step fails, show the error and stop.
7. Use one yardstick for all arms: the script in appendix B. Under
   `mask.compaction: flow_mask` the trainer's own exact rate keeps the passage
   slots, so it is not a deployment score.
8. Ignore the trainer's `eval` recall rows when judging memory. That battery
   asks other questions, with no system line.

## 3. Setup

```bash
ls scripts/check_v4_deployed_view_cpu.py   # must exist; if it does not, this
                                           # checkout lacks the change: stop, ask
git switch -c deployed-view-run
scripts/venv_setup.sh && scripts/venv_check.sh
export PY=/tmp/$USER/selfupdate-venv/bin/python
export PYTORCH_ALLOC_CONF=expandable_segments:True
export TQDM_DISABLE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 TRANSFORMERS_VERBOSITY=error
export CFG=configs/experiments/h100_smoke/qwen3_0p6b_v4_deployed_100items.yaml

$PY scripts/check_v4_deployed_view_cpu.py   # expect 13 lines starting with PASS
$PY scripts/check_error_transport_cpu.py    # expect PASS lines, no traceback
$PY scripts/audit_configs.py                # ten old findings, none about $CFG
```

All three must come out as described before you train anything.

Save appendix B as `/tmp/score_recitation.py` and appendix C as
`/tmp/close_answers.py`. They stay outside the repository.

If the free card is not number 0, change `model.device` in your copies of the
YAML. Do not renumber cards with `CUDA_VISIBLE_DEVICES` for v4.6 runs.

## 4. Reference points

Step 1. Let the teacher answer the 100 questions with the passage in view.

```bash
$PY scripts/build_teacher_cache.py --experiment $CFG
```

Write down the printed `hard-cut` share and the word-LCS, which says how well
the teacher itself quotes the passage. If the hard-cut share is above 10%, set
`cache.generation_extra_tokens: 256` in the YAML, rebuild, and use that YAML
from here on.

Step 2. Score the untrained model and the teacher.

```bash
$PY /tmp/score_recitation.py --experiment $CFG
$PY /tmp/score_recitation.py --experiment $CFG --with-passage
```

Expect about 0 for the first. Expect about 1 minus the hard-cut share for the
second. If the second is below 0.85, stop and report: the recorded answers are
not reproducible, so no arm can be judged.

## 5. Runs

Step 3. Choose the learning rate by local loss, never by recitation.

```bash
for LR in 1.0e-4 3.0e-4 1.0e-3; do
  sed -e "s/^run_name: .*/run_name: deployed_lr_$LR/" \
      -e "s/^  lr: .*/  lr: $LR/" \
      -e "s/^  epochs: .*/  epochs: 20/" $CFG > /tmp/deployed_lr_$LR.yaml
  $PY scripts/train.py --experiment /tmp/deployed_lr_$LR.yaml
done
```

Take the rate with the lowest `local_loss_left_mean` at epoch 20.

Step 4. Main run: `$CFG` with that rate, 300 epochs, its own `run_name`. Follow
it with:

```bash
$PY - runs/RUN_NAME/metrics.jsonl <<'EOF'
import json, sys
rows = [json.loads(line) for line in open(sys.argv[1])]
epochs = {r["epoch"]: r for r in rows if r["kind"] == "v4_epoch"}
for r in rows:
    if r["kind"] == "student_trajectory_eval":
        e = epochs.get(r["epoch"])
        left = e["local_loss_left"] if e else {}
        worst = max(left, key=left.get) if left else "-"
        print("epoch", r["epoch"],
              "share left", round(e["local_loss_left_mean"], 3) if e else 1.0,
              "worst block", worst, round(left.get(worst, 1.0), 3),
              "exact", round(r["student_exact_seq_rate"], 3),
              "argmax", round(r["student_argmax_acceptance"], 3))
EOF
```

`local_loss_left_mean` is the share of the passage's effect that the blocks
have not learned yet, averaged over blocks. It starts at 1.

- If it falls by less than 5% of its value over 50 epochs and is still above
  0.10, stop. Repeat once with `lora.r: 128` and `lora.alpha: 256`. If that
  also stalls above 0.10, go on to step 5 and let section 6 decide.
- If one or two blocks stay far above the rest, report their loss separately
  for the first token and for the other tokens. Pre-norm models can hold a very
  large state on the first token. Do not change the loss.
- Keep `hidden_loss: nmse`. In the small model the direction-only losses
  `cosine` and `l2mse` reached the same share left and recited only 12-15%.

Score the checkpoint:

```bash
$PY /tmp/score_recitation.py --experiment $CFG \
    --adapter runs/RUN_NAME/checkpoint --standard
```

The score must agree with the last `student_exact_seq_rate` to within two
items. If it does not, stop and find out why.

Step 5. End-to-end control on the sibling branch: same model, same 100 items and
answers, same LoRA size, ordinary backpropagation through the whole student.

```bash
$PY /tmp/close_answers.py --experiment $CFG --out /tmp/deployed_100_closed.jsonl
git fetch origin classic_kd
git worktree add ../selfupdate_kd origin/classic_kd   # skip if it exists
cat > /tmp/twin.yaml <<'EOF'
run_name: kd_twin_deployed_100items
data: {examples_path: /tmp/deployed_100_closed.jsonl}
mask: {mode: rag, compaction: remove}
train:
  method: kd
  online_teacher: true
  lr: 3.0e-4
  epochs: 100
  micro_batch: 1
  grad_accum: 10
  lora: {enabled: true, r: 64, alpha: 128}
eval: {every_epochs: 25}
EOF
(cd ../selfupdate_kd && $PY scripts/train.py --experiment /tmp/twin.yaml)
$PY /tmp/score_recitation.py --experiment $CFG --standard \
    --adapter ../selfupdate_kd/runs/kd_twin_deployed_100items/checkpoint
```

That branch needs the `jiwer` package; install it into the node-local venv.
Leave its `model.device` at `cuda`, because part of its evaluation is hard-wired
to that name; to use another card, set `CUDA_VISIBLE_DEVICES` for that command
only. Use the same r and alpha as the main run. If the control scores below 0.5,
train it for 300 epochs before you conclude anything.

Step 6. Switch one change off at a time, to see whether each one matters on a
real model. Same rate, rank and epochs as step 4.

- `mask.compaction: remove` with `v4_loss_positions: answer`
- `mask.compaction: flow_mask` with `v4_loss_positions: visible`, and
  `cache.source_compaction: remove` so that it reuses the same answers

Score both with appendix B and `--standard`.

## 6. Verdict

M is the main run's score and C the control's, both from appendix B. S is the
main run's last `local_loss_left_mean`. Apply the first line that fits.

| condition | verdict |
|---|---|
| C < 0.50 | NO VERDICT: the control cannot recite either |
| M >= 0.8 * C | SUPPORTED at this scale |
| S >= 0.10 | NOT TESTED: the blocks never learned their targets |
| S > 0.05 | UNFINISHED: train until S <= 0.05, then judge again |
| M < 0.2 * C | REFUTED at this scale |
| otherwise | PARTIAL: report M / C |

Do not soften or strengthen these words.

Damage is a separate result. Report the standard macro score of the untrained
model, the main run and the control side by side. In the small model
block-local training erased more earlier knowledge than the control did. Expect
that here and do not hide it.

## 7. Report

Write `REPORT.md` next to the main run's metrics and print it. One page:

1. The verdict line.
2. One row per arm (untrained, teacher with passage, main, control, two
   switch-offs): share left, exact score, standard macro, epochs, path.
3. Settings that differ from this prompt, and why.
4. Anything that failed or was skipped.
5. One proposed next step. If SUPPORTED, that is all 2,071 items of
   `data/combined/examples_v5rs_window.jsonl` with
   `v4_teacher_residency: auto` and a second seed. Ask before you start it.

## Appendix A: what the change does

For review only; it is already in this checkout. Files:
`src/selfupdate/config.py`, `train/validate.py`, `train/online_v4.py`.

1. `train.v4_loss_positions: visible`. In `_V4Cohort`, the loss rows are every
   row the student sees from row 0 to the end of the answer, passage excluded.
   Refuse it with `v4_teacher_source: cache`, which has no targets there.
2. `mask.compaction: remove`. In `_V4Cohort`, all student coordinates (lengths,
   keep mask, query rows, evaluation rows and ids) refer to the prompt without
   the passage, numbered from 0. Keep an index `source` from each such row to
   its teacher row (all rows outside `_priv_ranges(pair)`) and check that the
   token ids match. `teacher_ids` keeps the teacher's full length.
3. In `_online_teacher_capture`, the teacher still runs the ordinary prompt with
   the passage. Take the block inputs h[L-1] and the targets h[L] at the
   `source` rows. Everything after that stays as it is: adapters-off K/V of
   those rows at positions 0..n-1, one local step per block, the validation
   relay.
4. Allow `remove` only with the online teacher, one process, resident weights
   and `moe_mode: dense_or_black_box`. Refuse shared-KV and DeepSeek models.
5. `train.v4_log_loss_left: true`. Before the first update, measure each block's
   local loss with adapters disabled. With every `v4_epoch` row log
   `local_loss_left` (loss / starting loss, per block) and
   `local_loss_left_mean` (plain mean over blocks). Run the validation relay
   once at epoch 0.

It is correct when: the relay under `remove` equals the model's own forward on
the prompt without the passage (relative gap below 1e-5 in float32); block
inputs and targets equal the ordinary prompt's hidden states for the same
tokens; and with the old options the weights after two epochs are bit-identical
to those of the unpatched code.

## Appendix B: /tmp/score_recitation.py

Run it from the repository root.

```python
"""Share of items whose recorded teacher answer comes back exactly under
greedy decoding. One yardstick for every arm."""
import argparse
import sys

import torch

sys.path.insert(0, "src")
from transformers import AutoModelForCausalLM, AutoTokenizer

from selfupdate.config import load_config
from selfupdate.data.dataset import DistillDataset
from selfupdate.teacher.cache import TeacherCache, resolve_cache_dir

ap = argparse.ArgumentParser()
ap.add_argument("--experiment", required=True)
ap.add_argument("--adapter", help="PEFT checkpoint; omit for the untrained model")
ap.add_argument("--with-passage", action="store_true", help="teacher reference")
ap.add_argument("--standard", action="store_true", help="also ARC and HellaSwag")
args = ap.parse_args()

cfg = load_config("configs/base.yaml", args.experiment)
root, chash = resolve_cache_dir(cfg)
tok = AutoTokenizer.from_pretrained(cfg.model.name)
if tok.pad_token_id is None:
    tok.pad_token = tok.eos_token
data = DistillDataset(
    cfg.data.examples_path, TeacherCache(root, expect_hash=chash), tok,
    need_layers=[], student_compaction="remove",
    cache_source_compaction=cfg.cache.source_compaction or cfg.mask.compaction)
model = AutoModelForCausalLM.from_pretrained(
    cfg.model.name, dtype=torch.bfloat16).to(cfg.model.device)
if args.adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, args.adapter)
model.eval()

exact = 0
for pair in data.pairs:
    if args.with_passage:
        ids, start = pair.teacher_ids, pair.t_answer.start
    else:
        ids, start = pair.student_ids, pair.s_answer.start
    want = ids[start:]
    prompt = torch.tensor([ids[:start]], device=cfg.model.device)
    out = model.generate(
        prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
        max_new_tokens=len(want), eos_token_id=want[-1], pad_token_id=want[-1])
    exact += out[0, start:].tolist() == want
print(f"exact {exact}/{len(data.pairs)} = {exact / len(data.pairs):.4f}")

if args.standard:
    from selfupdate.eval.standard import STANDARD_TASKS, evaluate_standard
    got = evaluate_standard(
        model, tok, tasks=STANDARD_TASKS, limit=cfg.eval.standard_damage_limit,
        batch_size=cfg.eval.standard_damage_batch_size,
        device=cfg.model.device, keep_examples=False)
    print("standard macro", round(got["macro_accuracy"], 4),
          {name: row["accuracy"] for name, row in got["tasks"].items()})
```

## Appendix C: /tmp/close_answers.py

Run it from the repository root. It writes the same items with the teacher's
recorded answers filled in, in the format the `classic_kd` branch reads.

```python
"""Same items with the teacher's recorded answers filled in."""
import argparse
import json
import sys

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
cache = TeacherCache(root, expect_hash=chash)
tok = AutoTokenizer.from_pretrained(cfg.model.name)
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
print(f"{len(rows)} items; {len(changed)} do not re-tokenize to the recorded "
      f"ids: {changed[:5]}")
```

If more than five items do not re-tokenize, report them and drop them from
every arm.
