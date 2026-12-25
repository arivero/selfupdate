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

> **Changed on 25 December 2026.** The task was carried out on that day (paper 5,
> Section 7). By the owner's standing order in `AGENTS.md`, training through the
> whole model is never a result. Step 5 is withdrawn, the row "end-to-end control"
> below no longer counts, and neither does the verdict of section 6 that uses it.

Hypothesis: with every token except the passage in the loss, the deployed
prompt as the student's sequence, and Adam at a normal LoRA rate, v4.6 recites
without the passage about as well as end-to-end distillation of the same LoRA.

Evidence so far, as exact recitation with the passage removed. The small models
have 4 and 8 layers and learned 48 invented facts. GPT-1 is a real pretrained
model (12 blocks) and learned 16 invented lines.

| arm | small models | GPT-1 |
|---|---|---|
| untrained | 0% | 0 of 16 |
| both changes | 90-100% | 10 of 16 |
| passage removed, but only answer tokens in the loss | 2% | 0 of 16 |
| all tokens in the loss, but passage slots kept | 0-10% | not run |
| end-to-end control | 94-100% | 16 of 16 |

Two lessons from GPT-1 set the numbers below.

- It needs a much better fit. The first line came back with 3% of the starting
  local loss left, and 10 of 16 with 1%, at rank 64 and at rank 256 alike. In
  the small models recitation began at 12-14% and passed 90% at 5-7%.
- Matching the state of every layer costs rank for every token. At rank 256 the
  equations of step 7 held 508 tokens (23 of 23 lines) but only part of 1,064
  (34 of 48). Training at rank 256 needed fewer steps than at rank 64 (400
  instead of 600) and changed ordinary text a third as much. So this first run
  is small: 5 items, about 500 question and answer tokens, rank 256.

The GPT-1 runs used a separate program with the same rule, because this trainer
does not support GPT-1. This trainer has run on one pretrained model, on a CPU:
in two runs of 16 questions SmolLM2-135M-Instruct recited 22 of 32 answers with
1.3% of the loss left, and gave the right fact for 30 of 32. See
[paper 3](../paper/paper3_recite_then_read.md). It has not been run on a GPU or
on Qwen. Do not assume that it will work.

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
export CFG=configs/experiments/h100_smoke/qwen3_0p6b_v4_deployed_5items.yaml

$PY scripts/check_v4_deployed_view_cpu.py   # expect 18 lines starting with PASS
$PY scripts/check_error_transport_cpu.py    # expect PASS lines, no traceback
$PY scripts/audit_configs.py                # ten old findings, none about $CFG
```

All three must come out as described before you train anything.

Save appendix B as `/tmp/score_recitation.py` and appendix C as
`/tmp/close_answers.py`. They stay outside the repository.

If the free card is not number 0, change `model.device` in your copies of the
YAML. Do not renumber cards with `CUDA_VISIBLE_DEVICES` for v4.6 runs.

## 4. Reference points

Step 1. Let the teacher answer the 5 questions with the passage in view.

```bash
$PY scripts/build_teacher_cache.py --experiment $CFG
```

Write down the printed `hard-cut` share and the word-LCS, which says how well
the teacher itself quotes the passage. If any answer is hard-cut, set
`cache.generation_extra_tokens: 256` in the YAML, rebuild, and use that YAML
from here on.

Then write the same answers in the control's format:

```bash
$PY /tmp/close_answers.py --experiment $CFG --out /tmp/deployed_5_closed.jsonl
```

It must print `0 do not re-tokenize`. If an item does not, the control could
never score on it. Before you train anything, put the next line of
`data/combined/examples_v5rs_window_deciepoch100.jsonl` in its place, in a copy
of the examples file, and start step 1 again.

Step 2. Score the untrained model and the teacher.

```bash
$PY /tmp/score_recitation.py --experiment $CFG
$PY /tmp/score_recitation.py --experiment $CFG --with-passage
```

Expect 0 of 5 for the first and 5 of 5 for the second. If the second is below 4
of 5, stop and report: the recorded answers are not reproducible, so no arm can
be judged.

## 5. Runs

Step 3. Choose the learning rate by local loss, never by recitation.

```bash
for LR in 1.0e-4 3.0e-4 1.0e-3; do
  sed -e "s/^run_name: .*/run_name: deployed_lr_$LR/" \
      -e "s/^  lr: .*/  lr: $LR/" \
      -e "s/^  epochs: .*/  epochs: 200/" $CFG > /tmp/deployed_lr_$LR.yaml
  $PY scripts/train.py --experiment /tmp/deployed_lr_$LR.yaml
done
```

Take the rate with the lowest `local_loss_left_mean` at epoch 200. These are
planned short screens, not aborted runs. If two rates are within 10% of each
other, take the lower one: on GPT-1, 3e-4 recited as much as 1e-3 and changed
ordinary text a third less. Do not go above 1e-3 at this rank: 3e-3 made the
loss rise fourfold there and ruined ordinary text.

Step 4. Main run: `$CFG` with that rate, 2,400 epochs, its own `run_name`. One
epoch is one update on all 5 items, so this is the 12,000 items that
`AGENTS.md` asks for before a run may be judged. Follow it with:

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

- Let the run finish. If the share is then above 0.03 and fell by less than 5%
  of its value over the last 300 epochs, repeat once with `lora.r: 512` and
  `lora.alpha: 1024`. If that also stalls above 0.03, go on to step 5 and let
  section 6 decide.
- If one or two blocks stay far above the rest, name them in the report. Do not
  change the loss.
- Keep `hidden_loss: row_nmse`, which measures every token against its own size.
  Pre-norm models give the first token a giant state, and plain `nmse` measures
  every error in units of that one token, so its shares left cannot be compared
  between blocks. Recall on SmolLM2-135M was the same with both. Direction-only
  losses (`cosine`, `l2mse`) reached the same share left in the small model and
  recited only 12-15%.

Score the checkpoint:

```bash
$PY /tmp/score_recitation.py --experiment $CFG \
    --adapter runs/RUN_NAME/checkpoint --standard
```

The score must agree with the last `student_exact_seq_rate` to within one item.
If it does not, stop and find out why.

Step 5. (Withdrawn on 25 December 2026, see the note in section 1.)
End-to-end control on the sibling branch: same model, same 5 items and
answers, same LoRA size, ordinary backpropagation through the whole student.

```bash
git fetch origin classic_kd
git worktree add ../selfupdate_kd origin/classic_kd   # skip if it exists
cat > /tmp/twin.yaml <<'EOF'
run_name: kd_twin_deployed_5items
data: {examples_path: /tmp/deployed_5_closed.jsonl}
mask: {mode: rag, compaction: remove}
train:
  method: kd
  online_teacher: true
  lr: 3.0e-4
  epochs: 300
  micro_batch: 1
  grad_accum: 5
  lora: {enabled: true, r: 256, alpha: 512}
eval: {every_epochs: 100}
EOF
(cd ../selfupdate_kd && $PY scripts/train.py --experiment /tmp/twin.yaml)
$PY /tmp/score_recitation.py --experiment $CFG --standard \
    --adapter ../selfupdate_kd/runs/kd_twin_deployed_5items/checkpoint
```

That branch needs the `jiwer` package; install it into the node-local venv.
Leave its `model.device` at `cuda`, because part of its evaluation is hard-wired
to that name; to use another card, set `CUDA_VISIBLE_DEVICES` for that command
only. Use the same r and alpha as the main run. If the control scores below 0.5,
train it for 900 epochs before you conclude anything.

Step 6. Switch one change off at a time, to see whether each one matters on a
real model. Same rate, rank and epochs as step 4.

- `mask.compaction: remove` with `v4_loss_positions: answer`
- `mask.compaction: flow_mask` with `v4_loss_positions: visible`, and
  `cache.source_compaction: remove` so that it reuses the same answers

Score both with appendix B and `--standard`.

Step 7. Two extra arms without training. `scripts/solve_block_memory.py` solves
one ridge equation per block, from the bottom up, at the rank in the YAML. The
second command corrects the main run's checkpoint with one such sweep.

```bash
$PY scripts/solve_block_memory.py --experiment $CFG
$PY scripts/solve_block_memory.py --experiment $CFG \
    --start runs/RUN_NAME/checkpoint
for ARM in solved solved_on_trained; do
  $PY /tmp/score_recitation.py --experiment $CFG --standard \
      --adapter runs/h100_qwen3_0p6b_v4_deployed_5items_$ARM/checkpoint
done
```

Report both as rows of their own. They do not enter the verdict: in the sweep a
block reads what the blocks below it produce, as in v5, so it is not v4.6.

Step 8. Recite, then read. This repeats Section 6 of paper 3 on this model. Only
the recitation of 16 short passages is taught. Then 38 questions that were never
taught are answered in two steps: recite with the memory on, read with it off.

```bash
P=data/squad/recite16.jsonl
sed -e "s/^run_name: .*/run_name: recite16/" \
    -e "s#examples_path: .*#examples_path: /tmp/recite16_items.jsonl#" \
    -e "s/^    r: .*/    r: 512/" $CFG > /tmp/recite16.yaml
$PY scripts/rag_to_memory.py prepare --experiment /tmp/recite16.yaml --passages $P
$PY scripts/build_teacher_cache.py --experiment /tmp/recite16.yaml
$PY scripts/solve_block_memory.py --experiment /tmp/recite16.yaml \
    --protect-weight 0.01
$PY scripts/rag_to_memory.py score --experiment /tmp/recite16.yaml \
    --passages $P --adapter runs/recite16_solved/checkpoint
```

Print the whole result. With these commands and `r: 256`, SmolLM2-135M-Instruct
gave 33 of 38 for `recite_then_read_memory_off` and 31 of 38 for
`find_recite_read_by_looking_through_all`. This arm does not enter the verdict
either.

## 6. Verdict

M is the main run's score and C the control's, both from appendix B. S is the
main run's last `local_loss_left_mean`. Apply the first line that fits.

| condition | verdict |
|---|---|
| C < 0.50 | NO VERDICT: the control cannot recite either |
| M >= 0.8 * C | SUPPORTED at this scale |
| S >= 0.03 | NOT TESTED: the blocks never learned their targets |
| S > 0.01 | UNFINISHED: repeat once with 4,800 epochs and judge again |
| M < 0.2 * C | REFUTED at this scale |
| otherwise | PARTIAL: report M / C |

If the repeat is UNFINISHED too, report that and stop. Do not soften or
strengthen these words. Five items move a score in steps of
0.2, so give `student_argmax_acceptance`, the share of answer tokens that come
out right, next to every exact score of the main run.

Damage is a separate result. Report the standard macro score of the untrained
model, the main run and the control side by side. In the small model
block-local training erased more earlier knowledge than the control did. Expect
that here and do not hide it.

## 7. Report

Write `REPORT.md` next to the main run's metrics and print it. One page:

1. The verdict line.
2. One row per arm (untrained, teacher with passage, main, control, two
   switch-offs, two solved): share left where there is one, exact score,
   standard macro, epochs, path.
3. Settings that differ from this prompt, and why.
4. Anything that failed or was skipped.
5. One proposed next step. If SUPPORTED, that is more items at the same rank
   until recitation breaks: 10, 20 and 50 items (every 10th, 5th and 2nd line of
   `data/combined/examples_v5rs_window_deciepoch100.jsonl`), then all 100, which
   hold about 11,000 question and answer tokens. That measures capacity, the
   limit to expect. Ask before you start it.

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

Step 1 says what to do if an item does not re-tokenize.
