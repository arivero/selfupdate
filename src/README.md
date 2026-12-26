# The Python package `selfupdate`

The trainer of version 4.6 and what it needs. It teaches a language model one transformer block at a time: the teacher is the same model
with a passage in its prompt, each block gets the teacher's state in front of it and learns to put out the teacher's state behind it, and no
gradient passes from one block to another. One starts it from [`scripts`](../scripts/README.md); nothing here is run directly or installed.
The C, Fortran and JAX programs of the repository do not use this package.

Three files show the idea: `masking.py` (what the teacher sees and the student does not), `train/losses.py` (how far a block is from its
target) and `train/online_v4.py` (the lesson itself). A [guided tour](../docs/programmer_walkthrough.md) goes through them.

| File or folder | What is in it |
|---|---|
| `selfupdate/config.py` | all settings of an experiment, each with a comment, and how the YAML files are put together ([`configs`](../configs/README.md)) |
| `selfupdate/masking.py`, `chatfmt.py` | a question as four pieces (beginning, passage, rest, answer), and the chat formats of different models |
| `selfupdate/data` | the poem and the *Quijote* in lines (`poem.py`), the questions about them (`questions.py`), and both joined with the teacher's answers (`dataset.py`) |
| `selfupdate/teacher` | the teacher's states on disk (`cache.py`) or in the memory of one computer for several runs (`node_epoch0.py`); recorded thoughts (`generate.py`) |
| `selfupdate/train` | the trainer, see below |
| `selfupdate/eval` | tests: recall of the texts (`tasks.py`, `recite.py`), three benchmarks (`standard.py`), the distance of the student's words from the teacher's (`teacher_output.py`), tests of a model that is spread over several cards (`distributed_pp.py`), and where a wrong word comes from (`error_transport*.py`, `first_wrong_token.py`) |
| `selfupdate/utils` | the log of a run, random seeds, limits for processor threads |

In `selfupdate/train`:

| File | What it does |
|---|---|
| `layerwise.py` | the way in: loads, trains, checks that no gradient left its block, saves |
| `online_v4.py` | the lesson of one block, the order of the blocks, and the tests between the epochs |
| `validate.py` | refuses settings that the method does not allow |
| `losses.py`, `tuned_lens.py` | the ways to measure the distance to the teacher |
| `blocks.py`, `lora.py`, `moe.py`, `deepseek_ctx.py` | one block taken out of a model, its adapters, blocks with experts, and the special attention of DeepSeek-V4 |
| `runtime.py`, `shard_load.py`, `rotation.py` | loading a model whole, only the blocks that are needed, or one block at a time |
| `v4_store.py`, `relay_nccl.py` | the teacher's states calculated once and kept, and sent from one computer to the next |
| `telemetry.py`, `stop.py` | measurements on the way, and a clean end when a run is stopped |

[`runtime.md`](../docs/runtime.md) has the same map with more detail.
