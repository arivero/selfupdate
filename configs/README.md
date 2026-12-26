# Experiment files

One YAML file here describes one experiment of the Python trainer (`scripts/train.py`, version 4.6): which model, which questions, how the
text is hidden from the student, how the blocks are trained, and what is measured. Most of them belong to the campaigns of July 2026. The
programs of papers 5 and 6 take their settings on the command line instead ([`c`](../c/README.md),
[`paper5_programs`](../paper/paper5_programs/README.md)).

## How a file is read

[`base.yaml`](base.yaml) is read first, and the experiment file is laid over it. What the experiment file names wins, everything else stays
as it was. The large models have base files of their own (`experiments/h100_smoke/base_*.yaml`), so that an experiment file says only what
is new in it. These also name recorded answers of the teacher (`runs/vllm_h100/...`) that were never part of the repository.

```bash
python scripts/audit_configs.py                                      # checks all files here; ten old findings are known
python scripts/train.py --experiment FILE.yaml                       # laid over base.yaml
python scripts/train.py --config BASE.yaml --experiment FILE.yaml    # laid over another base file
scripts/launch_v4_stages.sh BASE.yaml FILE.yaml                      # several processes, each with its own share of the blocks
```

[`config.py`](../src/selfupdate/config.py) explains every setting, and [`validate.py`](../src/selfupdate/train/validate.py) refuses what
does not fit together. The sections are:

| Section | What it decides |
|---|---|
| `model` | the model's name on Hugging Face or its folder, the number format, the card |
| `data` | the file with the questions, see [`data`](../data/README.md) |
| `mask` | `mode`: where the passage stands in the teacher's prompt (`rag_system`: in the system message). `compaction`: what the student finds there: nothing (`remove`), blocked places (`flow_mask`) or, as a control, the passage itself (`intact`) |
| `cache` | where the teacher's answers and states are kept |
| `train` | passes over the questions (`epochs`), learning rate, size of the adapters (`lora.r`), how the distance to the teacher is measured (`hidden_loss`), who owns which blocks (`v4_stage_splits`) |
| `eval` | what is tested, and how often |

Words in the file names: `ppp4` stands for four processes that each own a quarter of the blocks and never wait for each other (`ppp1`,
`ppp2`, `ppp8` accordingly), `xnode` for two computers. With `rotate` the blocks visit the card one after the other, with `store` the
teacher's states are calculated once and kept. `e40` is 40 epochs, `r64` adapters of rank 64, `b32` 32 questions in a step, `evalin` tests
after every epoch. A `numgate` checks that one process (`sp`) and several (`shard`) give the same numbers.

## The campaigns

| Folder | Question | What came out |
|---|---|---|
| [`v5`](experiments/v5/README.md), [`v5rs`](experiments/v5rs/README.md) (12 July) | How should the teacher get the passage, and how much of it? | The files that prepare the teacher are left. Their questions were used until September |
| [`h100_smoke`](experiments/h100_smoke/README.md) (17 to 20 July) | Does the trainer work, and how fast? | Yes, up to 397 billion parameters. One pass over 2,071 questions took a model of 122 billion parameters 202 seconds on one card and 20 on eight |
| [`spec_verify`](experiments/spec_verify/README.md) (19 and 20 July) | Does the trainer compute the same model as the program that wrote the teacher's answers? | It would have written the same token in 99.5 to 99.95% of all places |
| [`train_sweep`](experiments/train_sweep/README.md) (20 July) | Which optimizer, which learning rate? | Plain gradient descent at 3e-6 was chosen. None of the five settings taught much |
| [`train40`](experiments/train40/README.md) (20 July) | Can the model recite after 40 epochs? | No, in none of four models |
| [`train50`](experiments/train50/README.md) (24 to 26 July) | Do larger adapters, another distance or a higher rate help? | No, and some of them do harm |
| [`teacher_references`](teacher_references/README.md) (6 to 14 July) | How well does an untaught model answer with the passage in front of it? | From 29% of the words (GPT-OSS-20B) to 99% (Gemma 4 31B) |

So the July campaigns taught no model to recite. The [close-out of September](../docs/project_final_writeup_2026_09.md) sums them up, and
[paper 3](../paper/paper3_recite_then_read.md) tells what had been missing.

## Single files in `experiments`

| Files | What they are for |
|---|---|
| `data_*.yaml` | for `scripts/build_dataset.py`, which writes the question files ([`data/poem`](../data/poem/README.md), [`data/combined`](../data/combined/README.md)) |
| `eval_*.yaml` | recall tests of July for a program (`evaluate.py`) that was removed on 23 July. They can no longer be run |
| `gemma4_26b_a4b_*.yaml` | Gemma 4 26B-A4B on four cards, 23 July to 12 August. Two runs of more than 200 epochs lost ability and recited nothing ([`runs`](../runs/README.md)). Attention contexts that are renewed after every epoch (`refresh`) changed nothing. The attempts on two computers (`ppp8_2node`) failed or hung, and the first run at rank 64 stopped at its check of the numbers |
| `sweep_quijote_ix.yaml` | chapter IX of *Don Quijote* for a Qwen3 model, with one block in memory. The commands stand at its top, the results in [paper 5](../paper/paper5_room_after_all.md), Section 8 |
