# The programs around the Python trainer

These programs prepare, run and judge the lessons of the Python trainer, as in the campaigns from July to September 2026. Some of papers 3
and 4 that are meant for further use are here too. Whoever wants to teach a model a text on one ordinary graphics card is better served by
the C programs in [`c`](../c/README.md).

All commands are given from the root of the repository. They need Python 3.12 with the packages of
[`requirements-cu128.txt`](../requirements-cu128.txt) and [`requirements-optional.txt`](../requirements-optional.txt); `venv_setup.sh`
installs them with `uv` into `/tmp`, and `venv_check.sh` tests the result. The programs find the package in [`src`](../src/README.md) by
themselves, and most of them explain their use at the top or with `--help`. For a first look without a graphics card:

```bash
python scripts/audit_configs.py                   # checks all experiment files; ten old findings are known
python scripts/check_v4_deployed_view_cpu.py      # does the trainer do what it says? tiny random models, a few minutes
```

## Texts, questions and the teacher

| Program | What it does |
|---|---|
| `fetch_poem.py`, `fetch_quijote.py` | fetch Machado's poem and *Don Quijote* and cut them into lines ([`data`](../data/README.md)) |
| `build_dataset.py` | writes the questions |
| `build_teacher_cache.py` | lets the teacher answer them with the passage in its prompt, and keeps its answers and states |
| `benchmark_vllm_generation.py` | writes the teacher's answers with vLLM, which is faster for large models |
| `rag_generation_gate.py`, `cache_generation_gate.py` | is the teacher good enough? The first one needs score files from a program that was removed in July |
| `vendor_standard_eval.py` | made the benchmark files in [`data/eval`](../data/eval/README.md) |

## Teaching

| Program | What it does |
|---|---|
| `train.py` | the trainer, version 4.6: each block alone, on the teacher's states. [`configs`](../configs/README.md) explains the experiment files |
| `launch_v4_stages.sh`, `merge_v4_adapters.py` | the same in several processes that share the blocks, and their adapters put together |
| `sweep_blocks.py` | teaches one block after the other with only that block in memory (paper 4, Section 9) |
| `solve_block_memory.py` | solves one equation for each block instead of training (paper 3, Section 4) |
| `recite_text.py` | cuts a long text into parts, and recites it from one request (paper 4, Section 7) |
| `rag_to_memory.py` | teaches passages, then asks new questions: recite first, then read (paper 3, Section 6) |
| `train_oom_backoff.py` | starts `train.py` again with smaller steps if the card's memory was too small |
| `trainv5.py`, `trainv6.py` | experimental trainers of July to September, in which a block reads what the blocks below it really produce. They led to the results in the [close-out](../docs/project_final_writeup_2026_09.md). To run them again one would need the teacher's recorded answers (`runs/vllm_h100`), which are not in the repository |
| `v5_teacher_*`, `v5w2_*`, `v5_alia_answers.sbatch` | what belonged to `trainv5.py`: where does the teacher look at its passage, how good are its answers, and the start of the August runs |

## Looking at results

| Program | What it does |
|---|---|
| `v4_run_report.py`, `v4_report.sbatch` | draw a PDF from the measurements of a run ([examples](../runs/README.md)) |
| `compare_v4_shard_numerics.py` | do one process and several give the same numbers? |
| `error_transport_report.py` | where does a taught model go wrong: in the block itself, or because the blocks below it have changed? |
| `check_*.py` | tests on the processor for the trainer, its evaluation, the comparison above and some statements of the documents |

## For the cluster

| Files | What they do |
|---|---|
| `qwen_ppp4_50.sbatch`, `spec_g26b_*.sbatch`, `trainv5.sbatch`, `trainv6.sbatch` | whole campaigns as Slurm jobs. They name the partition of one cluster, or read it from `.campaign_env.sh` |
| `stage_*.sh`, `shm_lease_gc.sh`, `job_tmp_runtime.sh`, `warm_python_runtime.sh` | copy models and states to a node's own memory, and clean up afterwards |
| `gpu_*.sh`, `vram_guard.sh`, `v4_stage_reaper.sh`, `pipeline_tail.sh` | share cards among many jobs, and watch them |
| `l40s_setup.sh`, `l40s_exec.sh` | the same Python programs on nodes with an older driver ([`runtime`](../runtime/README.md)) |
| `claude_review*.sbatch` | woke an agent on fixed days to look at the running campaign |
