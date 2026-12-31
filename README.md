# selfupdate

*The Pierre Menard Program: a language model takes what stands in its prompt into its weights, one layer at a time.*

A model that has a text in its prompt can recite it, obey it and answer questions about it. When the conversation ends, the text is gone. Here it stays in the weights, and the model can recite it in a later conversation. The teacher is the model with the text in its prompt, and the student is the same model without it. Each layer of the student learns by itself to reproduce the teacher's internal state after that layer. No gradient passes from one layer to another, and the predicted words play no part in the training. So a graphics card needs room for one layer and its working memory, and it can teach models that are larger than itself.

## What works now

On one RTX 3060 with 12 GB, with all layers taught ([paper 6](paper/paper6_larger_than_the_card.md), a draft that still changes):

| Model | Weights | What it learned | Result, without the text in the prompt |
|---|---|---|---|
| Qwen3-14B | 29.5 GB | 32 passages; taught unrounded, then in 4 bits | writes 31 of 32 if asked as in the lesson. In a [sealed exam](EXPERIMENTS.md#the-final-experiment-what-came-out-28-december-2026-evening) it wrote 30 after another greeting, 21 under another system prompt, 7 after another question, and none when the request had other words |
| Qwen3-1.7B | 4.1 GB | 32 other passages, each in eight settings from a large pool of requests; whole matrices, then in 4 bits | writes 152 of 160 in the new settings of a [second sealed exam](EXPERIMENTS.md#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026) |
| Qwen3-30B-A3B | 61 GB | 32 passages, unrounded | predicts every word of 29 of them from the words before it, and 99.8% of the words in all; under two hours, 8.4 GB of the card ([counted again](EXPERIMENTS.md#a-lesson-that-examined-another-student-31-december-2026) on 31 December, before that we had written 32) |
| Qwen3-32B | 65.5 GB, larger than the card even in 4 bits | 32 passages; all weights of all 64 layers taught unrounded, then in 4 bits | writes all 32, and 113 of 160 in the new settings of the second sealed exam. One night, 11.7 GB of the card; benchmark 70.3 (70.7 before) |
| Qwen3-14B | | 24 facts told in a conversation, after a lesson of 32 passages | answers 64 of 72 questions about them in the best of five runs, and still recites the lesson word for word if it is asked as it was taught |
| Qwen3-4B | | the 32 passages, told like facts | answers 96 of SQuAD's 183 questions about them; it had been 20 |
| Qwen3-1.7B | | a system prompt with three rules | follows it in 95% of the answers, as often as with the prompt in front |

Two findings of December 2026 make lessons last. A text that is taught in varied conversations comes back in conversations that were never taught, if the lessons draw on a large pool of them: with a small pool Qwen3-0.6B recited 96 of 160 in the new settings of a sealed exam, and 135 with a larger one by other authors. And a word must not be asked for what the student cannot know yet: before the request names the text, the teacher already has it in its prompt.

What was known before and what seems to be new stands in [paper 6, Section 9](paper/paper6_larger_than_the_card.md#9-known-and-new).

What does not work yet: a taught model recites too readily, and a request for an unknown passage that resembles a taught one can bring words of the taught one. A model that recites a passage answers few questions about it unless it recites the passage first. And the large models are weaker in new settings than the small ones: after another question Qwen3-32B writes 16 of the 32 passages.

## Where to go

- **Run it:** [`c/`](c/README.md) is the program in C and CUDA, without Python. `sweep` teaches, `say` answers, and `say --learn` learns while it talks. [`fortran/`](fortran/README.md) and [`jax_sweep/`](jax_sweep/README.md) have the same method in its plainest form ([how fast each of them is](fortran/README.md#how-fast-is-it)).
- **Read it:** [paper 3](paper/paper3_recite_then_read.md) (what learning layer by layer needs), [paper 4](paper/paper4_how_much_fits.md) (how much a model can hold, and chapter IX of *Don Quijote*), [paper 5](paper/paper5_room_after_all.md) (the harm to the rest of the model, on a 12 GB card), [paper 6](paper/paper6_larger_than_the_card.md) (models larger than the card).
- **Look something up:** [EXPERIMENTS.md](EXPERIMENTS.md) is the notebook, with what failed as well. [`paper/README.md`](paper/README.md) lists every experiment with its programs and data.
- **The Python pipeline** for clusters, on which the first campaign ran (July to September 2026), is obsolete. It is described below for the record. Its [final write-up](docs/project_final_writeup_2026_09.md) closes that campaign: learning on the teacher's states alone gave limited gains in recall. [Why, and what changes that](EXPERIMENTS.md#the-teachers-states-as-inputs-once-more-28-december-2026).

[Astra Max's research proposal](docs/layerwise_runtime_learning_proposal_astra_max.md) sets out experiments on learning during a conversation, with an applied program for literary expertise on Machado and Cervantes.

## The Python pipeline of July (v4.6, obsolete)

**Obsolete since December 2026.** It taught no model to recite, and no new experiment uses it. From here to the end this page describes it as it was, for readers of the first campaigns. The programs in use are in [`c/`](c/README.md).

This pipeline has one training law.  For every block `L`, the input and target
are adjacent hidden states from the frozen teacher:

```text
teacher h[L-1] -> trainable block L -> compare with teacher h[L]
```

The trainable student block output carries gradients through that block's
weights, but no training loss consumes the student's own upstream trajectory.
Blocks and answer positions are therefore independent, so multi-GPU execution uses PPP:
independent processes own disjoint contiguous block ranges.  There are no
training activation boundaries, student relays, or wavefront dependencies.

The student still runs an ordinary full censored forward pass for validation
and generation.  Those states flow through the full model to predict tokens;
the resulting cross-entropy/KL, recall, and damage measurements have zero
optimizer weight and never enter backward.

## Scientific contract

- Inputs are detached teacher `h[L-1]`; targets are teacher `h[L]`.
- Attention context is teacher-recorded and detached.  `student_refresh`, when
  selected, refreshes projections of teacher inputs; it is not a student
  hidden-state trajectory.
- Only the owned block receives gradients.  Embedding, final norm, vocabulary
  head, foreign blocks, and all validation paths remain frozen.
- Censorship is `flow_mask` (passage slots kept and masked) or `remove`
  (passage rows absent, every other row at its deployed position); `intact`
  is the diagnostic control.
- `CE-eval-loss` and `KL-eval-loss` are whole-training-set evaluation metrics,
  never objectives.
- The staged checkpoint manifest assigns every block to exactly one owner;
  `scripts/merge_v4_adapters.py` merges by ownership, never averaging.

The authoritative protocol is
[docs/training_pipeline_v4.md](docs/training_pipeline_v4.md).  See
[docs/runtime.md](docs/runtime.md) for execution and
[docs/programmer_walkthrough.md](docs/programmer_walkthrough.md) for a compact
code tour.  Earlier v1–v3 protocols remain in explicitly archived documents
and Git history only; their training code and active configurations are not in
this source tree.

## Layout

```text
configs/            v4 experiment and evaluation YAMLs
data/               datasets and vendored evaluation inputs
caches/             teacher caches (gitignored)
runs/               run outputs/checkpoints (gitignored)
scripts/            v4 cache/train/eval/analysis/launcher tools
src/selfupdate/     v4 runtime, teacher store, evaluation, and utilities
```

Two more directories, `defactorised/` and `compressed/`, preserved the script
genealogy produced before the v4 source cleanup.  They left the branch on
23 July 2026 and are still in its [history](https://github.com/arivero/selfupdate/tree/5d2d8a6c4b10b931980f34ff347689e970ba3a8e).

## Runtime

Create the disposable node-local environment; never install the package
editable and never put the venv on Lustre:

```bash
scripts/venv_setup.sh
scripts/venv_check.sh
PY=/tmp/$USER/selfupdate-venv/bin/python
$PY scripts/audit_configs.py
```

Every entry point pins this checkout's `src` itself.  See
[docs/h100_bringup.md](docs/h100_bringup.md) for model/cache staging and the
CUDA/runtime pins.

Single-process v4 training. The teacher comes first: its answers and states are
kept in the memory of this computer (`/dev/shm`), where the trainer looks for them.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
$PY scripts/build_teacher_cache.py --coordinated-node-cache --config configs/base.yaml \
  --experiment configs/experiments/h100_smoke/base_qwen3_0p6b_v4_lora.yaml
$PY scripts/train.py --config configs/base.yaml \
  --experiment configs/experiments/h100_smoke/base_qwen3_0p6b_v4_lora.yaml
```

Independent PPP stages use `scripts/launch_v4_stages.sh`; the stage count,
physical devices, ownership cuts, relay transport, teacher source, and
residency are read from the experiment config.  The launcher is coordination
only: training itself has no inter-stage student activation edge.

## Evaluation and certification (v4.6, obsolete)

The trainer performs the ordinary live PP student battery at synchronized
epoch boundaries with the live stage-owned weights; rotary and
architecture-specific cache side channels stay native. There is no
reconstructed evaluator. `scripts/compare_v4_shard_numerics.py` compares
single-process and independent-shard artifacts;
[certs/README.md](certs/README.md) describes the current on-demand workflow.
Locality certification runs at training end and withholds checkpoint
publication if gradients escape the owned block or touch the frozen
vocabulary stack.

`scripts/error_transport_report.py` replays a small item set from a saved
checkpoint. It separates each block's local fit from the drift of its attention
context and tabulates the first wrong token by task. The identity uses standard
calculus; its application to frozen teacher K/V is new here and unreviewed. See
[docs/training_pipeline_v4.md](docs/training_pipeline_v4.md#error-transport-diagnostic).

Migration from removed evaluator entry points is documented in
[`docs/v4_6_migration.md`](docs/v4_6_migration.md).

## Experimental v6 monolith

[`scripts/trainv6.py`](scripts/trainv6.py) is an isolated experimental
successor for Gemma-4-31B and Qwen3.6-27B. It is not imported by, dispatched
from, or described as pipeline v4.6. Its causal laws, strict launch gates, and
content-first metric schema are documented in
[`docs/trainv6_monolith.md`](docs/trainv6_monolith.md).

Historical experiment evidence remains in `EXPERIMENTS.md`, `issues.md`, and
the dated report documents.  It is evidence about retired protocols, not a
way to re-enable them in this checkout.
