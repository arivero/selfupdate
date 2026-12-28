# selfupdate — v4.6 teacher-forced block distillation

The [final project write-up (14 September 2026)](docs/project_final_writeup_2026_09.md)
closes the experimental campaign, including Qwen seed 43's completed 40-epoch
run. Local learning produced limited, task-dependent recall gains, but no v6
method met the campaign's promotion criteria. The campaign queue is empty.
The supported runtime described below remains available for reproduction.

[Paper 3 (24 December 2026)](paper/paper3_recite_then_read.md)
([PDF](paper/paper3_recite_then_read.pdf)) continues from there: what
block-local recall needs, a first pretrained model on which it works in this
repository, and why the student should recite a passage before it answers.

[Paper 4](paper/paper4_how_much_fits.md)
([PDF](paper/paper4_how_much_fits.pdf)) asks how much such a memory holds, uses
many memories one at a time, and recites chapter IX of *Don Quijote* with
`scripts/recite_text.py`. Its Section 9 teaches a model with one block in
memory; `scripts/sweep_blocks.py` does that for the experiment files here, and
`configs/experiments/sweep_quijote_ix.yaml` is ready for Qwen3.

[Paper 5](paper/paper5_room_after_all.md)
([PDF](paper/paper5_room_after_all.pdf)) repeats these tests with Qwen3 models
on one 12 GB card and measures the damage. Taught one block at a time, with
similar ordinary requests protected, Qwen3-1.7B recites 31 of 32 passages and
keeps nearly all its other abilities while the memory is on. Only the upper half
of its blocks was taught there, a shortcut that we no longer take.

[Paper 6](paper/paper6_larger_than_the_card.md) is a draft and still changes.
It takes the method to models that are larger than the 12 GB card. Qwen3-14B
(29.5 GB of weights) was taught in full resolution, all 40 blocks, and rounded
to 4 bits block by block. It recites all 32 passages from a file of 7.4 GB, and
its benchmark is 69.0 (69.3 before). Qwen3-30B-A3B (61 GB) learned them in
all its 48 blocks in two hours, with 8.4 GB of the card, and its benchmark is
62.7 (63.3 before). Qwen3-32B (65.5 GB) does not fit on the card even in 4 bits.
It was taught in all its 64 blocks in one night, in full resolution, and writes
29 of the 32 passages without an error from its 4-bit weights. A text that is taught with one fixed request comes back with
this request only. Taught in varied settings, with as many steps, Qwen3-1.7B
recites 28 to 32 of the 32 passages in settings that it never saw. The teacher
knows the text before the request has named it, the student cannot. Since a word
is not asked for that any more, Qwen3-0.6B recites 199 of 256 lesson texts instead
of 151 and leaves ordinary talk under other system prompts alone. When its
matrices learn as a whole, without adapters, it recites 246 of them, and 123 of
128 passages in settings that it never saw. These settings were close to those of
the lesson. A [sealed exam](EXPERIMENTS.md#the-final-experiment-what-came-out-28-december-2026-evening)
by another author shows the limit: after such a lesson Qwen3-14B writes 31 of 32
passages when it is asked as in the lesson, 30 after new greetings, 21 under new
system prompts, 7 after another question, and none when the request comes in
quite other words. Lessons with much more variety are being tested.

[`c/`](c/README.md) is the program for that, in C and CUDA without Python:
`sweep` teaches, `say` answers. With `say --learn` a model can be told facts
while it talks, and keeps them in its weights. In one test Qwen3-14B learned 24
facts after its lesson of 32 passages. It answers 64 of 72 questions about them,
56 of the 63 that it had not practised by itself, and still recites all 32
passages. Told the passages themselves, Qwen3-4B answers
96 of SQuAD's 183 questions about them with nothing in the prompt, 20 before
([how, and what was known before](EXPERIMENTS.md#what-it-is-told-and-what-it-was-taught-27-december-2026)).
[`fortran/`](fortran/README.md) has the same method in its plainest form, for
gfortran and for NVIDIA's nvfortran, and [`jax_sweep/`](jax_sweep/README.md) has
it in JAX. All of them first needed the same time, because all of them waited
for the card's memory. A training step that sends fewer numbers through it takes
45 to 85% of the time, and the lessons come out the same
([how](fortran/README.md#how-fast-is-it)):

![Milliseconds for one training step in C, Fortran and JAX, by the book and with the quick step](fortran/race.png)

Looking for one particular experiment? [`paper/README.md`](paper/README.md) lists
them with the place where each is told and the programs and data behind it.
[EXPERIMENTS.md](EXPERIMENTS.md) (last section) has the goals and the current
state.

[Astra Max's research proposal](docs/layerwise_runtime_learning_proposal_astra_max.md)
sets out experiments on layerwise learning during concurrent inference, with
explicit timing, memory, retention and evaluation criteria, including an
applied program for literary expertise on Machado and Cervantes.

This checkout has one training law.  For every block `L`, the input and target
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

## Evaluation and certification (v4.6)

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
