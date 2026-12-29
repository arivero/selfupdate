# Pipeline-v4.6 runtime guide

> **Obsolete since December 2026.** This page describes the Python pipeline of the first campaigns, which no new experiment uses. The programs in use are in [`c/`](../c/README.md).

This document describes what was the only training runtime of this branch in July 2026:
pipeline v4.6. The scientific protocol and full knob contract live in
[`training_pipeline_v4.md`](training_pipeline_v4.md). Pipeline-v1/v2/v3
implementations and their student-trajectory training inputs are historical;
Git history and the explicitly archived protocol documents preserve them.
Native stage-owned evaluation and cache provenance are documented in
[`distributed_pp_evaluation.md`](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/distributed_pp_evaluation.md),
which left the branch on 23 July 2026 and is linked here from its history.

## Executable map

| file | responsibility |
|---|---|
| `scripts/train.py` | load configuration, select an optional v4 stage, and pin imports to this checkout |
| `scripts/launch_v4_stages.sh` | coordinate independent PPP stage processes |
| `src/selfupdate/train/layerwise.py` | construct the common runtime and dispatch pipeline v4.6 |
| `src/selfupdate/train/online_v4.py` | teacher tensors, block-local updates, validation relay, epoch battery, locality certification, and publication |
| `src/selfupdate/train/v4_store.py` | fill-once relayed teacher-store construction |
| `src/selfupdate/train/rotation.py`, `shard_load.py` | stage-owned weight materialization and residency transport |
| `src/selfupdate/train/relay_nccl.py` | cross-node boundary and store-fill transport over NCCL |
| `src/selfupdate/train/validate.py` | reject configurations outside the v4 contract |
| `src/selfupdate/train/losses.py` | absolute block-local hidden losses |
| `scripts/merge_v4_adapters.py` | optional transient serving collation of disjoint LoRA shards; never an evaluation or durable run artifact |
| `scripts/compare_v4_shard_numerics.py` | compare single-process and independently sharded results |
| `src/selfupdate/eval/distributed_pp.py` | synchronous live-owner standard, recall, a/b/a′ evaluation |
| `src/selfupdate/eval/error_transport.py`, `error_transport_relay.py`, `first_wrong_token.py` | evaluation-only split of the relay error into local fit and context drift: on demand, or per relay epoch with `train.v4_error_transport_items` (default 0) |
| `scripts/error_transport_report.py`, `check_error_transport_cpu.py` | replay of a saved checkpoint for that diagnostic, and its CPU self-check |

Every Python entry point inserts this checkout's `src/` directory into
`sys.path`. The shared node-local environment intentionally contains no
editable `selfupdate` installation.

## The sole training dataflow

For block `L`, pipeline v4.6 trains

```text
i_L = stopgrad(context h[L-1])
y_L = block_L^student(i_L; frozen teacher attention context)
loss_L = HiddenLoss(y_L, teacher h[L])
```

Both the residual input and attention context are detached and fixed during a
local step. Under the legacy `teacher_frozen` setting the attention module
receives adapters-off uncensored teacher K/V; the legal-A diagnostic receives
adapters-off flow-censored K/V. Attention censorship is encoded in the mask.
The backward graph contains exactly the current block's trainable parameters;
it cannot reach another block, embedding, final norm, vocabulary head,
teacher tensor, or frozen context.

The student's own hidden trajectory is never a training input. A "student
step" means the block's trainable weights are enabled; it does not mean that
its input came from a preceding student block. `validate_knob_schedule`
enforces `pipeline_version: 4`, `trajectory_source: teacher_hidden`, a
block-local hidden loss, and `conn_window <= 1`. The sole increment variant,
`delta_cosine`, is anchored on the same detached teacher block input; it never
consumes a preceding student block's output.

## Teacher tensor production and residency

The runtime obtains the same typed per-(layer, cohort) product through one of
three sources:

- `cache`: read a full-teacher-input cache;
- `online`: run one adapters-off teacher forward for the cohort;
- `store`: perform one relayed teacher pass before training and retain the
  stage-local products.

The product supplies block input, target, and frozen attention context.
`gpu_corpus`, `cpu_stream`, and `rebuild` describe where or whether products
persist; they do not alter the objective. Every source must preserve the
default context `i_L = teacher h[L-1]` and target
`teacher h[L]` exactly.  The opt-in diagnostic
`train.v4_context_source: flow_censored_teacher` instead uses an
adapters-off, fully flow-censored `i_L = h_c[L-1]` for both the query and
frozen K/V, while retaining the uncensored `target_L = h_u[L]`.  Both are
detached: the trainable block L is still the only differentiable operation.
This repair is deliberately accepted only for online, fully resident,
single-process execution; cache/store, staged, rotary, compressed-context,
and recurrent routes fail loudly rather than inherit new semantics silently.

`v4_kv_source: student_refresh` is a narrowly named context refresh: adapters
are enabled when regenerating frozen K/V, but the projection inputs and block
residual inputs remain teacher hidden states. It is not student-trajectory
training. For a campaign that adapts Q/K/V matrices, refresh is required at
every epoch boundary (`v4_kv_refresh_epochs: 1`): Q is computed
differentiably from teacher `h[L-1]` by the current block, while detached K/V
is regenerated from the same teacher `h[L-1]` with the same adapter epoch.

## Complete decoder-matrix LoRA coverage

For Gemma4 and Qwen3.6, LoRA attaches to every ordinary `nn.Linear` inside
each owned text decoder block, including hybrid/linear attention projections,
shared experts and router projections. Packed MoE expert banks
(`experts.gate_up_proj` and `experts.down_proj`) and bare router matrices are
`nn.Parameter`, not `nn.Linear`; they use PEFT `target_parameters` and require
`train.lora.expert_parameters: true`. Discovery fails loudly if such MoE
matrices exist while that flag is false. Vision, embedding, final norm and LM
head remain excluded.

Packed adapters use name-keyed Kaiming-A/zero-B initialization so an owned
layer is bit-identical under full-model and stage-scoped attachment. Their
size is material: Gemma-4-26B complete LoRA has 495,790,080 parameters at r16
and 1,983,160,320 at r64; Qwen3.6-35B-A3B has 946,698,880 at r16.

## PPP means independent layer shards

Pipeline-v4 PPP is not ordinary pipeline parallelism and has no activation
handoff in training. `v4_stage_splits` partitions blocks into contiguous
ranges. Each stage process owns one range, trains only that range, and
publishes only its adapter tensors and manifest. Since every block already has
a teacher-fixed input and target, stages train independently.

```text
teacher store ─┬─> stage 0: blocks 1..a     ─> stage0 checkpoint
               ├─> stage 1: blocks a+1..b  ─> stage1 checkpoint
               └─> stage 2: blocks b+1..n  ─> stage2 checkpoint
```

No edge carries a training activation between stages. `model.pipeline_split(s)`
belongs to the retired PP loader and is rejected for v4; ownership is expressed
by `train.v4_stage_splits` and `v4_stage_devices`. Sharding is a placement
transformation, so equal-seed single-process and staged runs must agree block
by block.

Large-model stages may use scoped loading and block rotation. Rotation changes
residency only: frozen weights and, for Adam, matching optimizer state are
paged while the same teacher tensors and update are used.

## End-to-end student trajectory exists only for validation

Deployment validation deliberately performs the computation forbidden as a
training input. Under `torch.no_grad()`, `_student_trajectory_eval` embeds
censored student tokens and runs an ordinary full causal forward through every
block on the student's evolving states. It reports `student_trajectory_eval`
cross-entropy and KL divergence through the frozen head with
`evaluation_only=true`, `used_for_backward=false`, and
`optimizer_weight=0.0`.

In a single process this is one full walk. In a staged run, the validation
relay alone sends detached boundary states from one stage to the next; the
last stage computes the metrics. These boundaries are evaluation data, not
PPP training dependencies. Generation, recall, standard-damage, and
parameter-delta probes are likewise evaluation-only.

Cross-node stages use NCCL/InfiniBand for validation boundaries while
co-located neighbors may use node-local `/dev/shm` for the asynchronous
fixed-sequence relay. Epoch batteries use a separate all-rank NCCL group and
never materialize adapter shards or a complete model. Gemma shared K/V is an
explicit side channel in both protocols; rotary owners page their own block
when it is their turn.

## Locality, numerical, and publication gates

- Store-backed stage-scoped runs certify inline after relay drain/barrier and
  before Adam-state or checkpoint publication, while their exact fill-once
  entries and typed contexts are still alive.  The gate checks every owned
  layer for finite positive local signal, exact-zero gradients on every other
  real block and the frozen vocabulary/lens stack, and byte-exact preservation
  of adapters and optimizer state.  Cache/online sources retain the legacy
  `certify_locality_v4` path.
- `scripts/compare_v4_shard_numerics.py` checks that independent ownership
  reproduces corresponding single-process updates.
- Each stage writes a manifest and retains its own LoRA checkpoint as the
  durable scientific/resume artifact.
- A failed locality contract must not publish a completed checkpoint.
- Teacher-forced and student-trajectory CE/KL remain distinctly named. Both
  are evaluation-only, but answer different questions.

Validate configuration before spending GPU time, and use the stage launcher
instead of inventing stage commands:

```bash
/tmp/$USER/selfupdate-venv/bin/python scripts/audit_configs.py
scripts/launch_v4_stages.sh BASE.yaml EXPERIMENT.yaml
```

Use the node-local runtime and cache rules in `AGENTS.md`. Numerical claims
require v4 locality and shard-equivalence evidence; historical v1-v3
fingerprints are not a certification gate for this runtime.
