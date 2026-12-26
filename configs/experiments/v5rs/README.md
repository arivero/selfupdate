# Preparing the teacher: the passage in the system message (12 July 2026)

Before a block can learn from the teacher, the teacher has to answer the questions with the passage in its prompt, and its states have to be
kept. Each file here describes one such preparation with the same 2,071 questions about Machado's *La tierra de Alvargonzález* and the first
four chapters of *Don Quijote*. Three things were to be compared:

| What varies | In the file name |
|---|---|
| the model | `0p6b`, `1p7b`, `4b`: Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B |
| how much text the teacher gets | `window`: the lines asked for and four more on each side; `chapter`: the whole chapter, or the whole part of the poem |
| what the student gets in its place | `remove`: nothing; `pad_random`: as many random words |

In [`v5`](../v5/README.md) the passage came as the answer of a search tool. Here it stands in the system message, introduced by "You
remember this text literally" (in Spanish), and nothing else is different.

## What came out

The training runs that belonged to these files used a method that the project gave up two days later, and their settings were deleted on 14
July. An [interim report](https://github.com/arivero/selfupdate/blob/168de9a154fd62ab1e47f87c7c765230f0505e97/runs/v5rs_style_report.md) of
12 July compares some of them; it says nothing about the present method. What lasted is the question file with the short passages,
[`examples_v5rs_window.jsonl`](../../../data/combined/README.md): every campaign until September used it.

How well models answer these questions with the passage in the prompt is in [`teacher_references`](../../teacher_references/README.md).

## How to repeat it

One NVIDIA card is enough for these three models. The answers and states go to `caches/` and need much room on the disk:

```bash
python scripts/build_teacher_cache.py --experiment configs/experiments/v5rs/cache_0p6b_window_remove.yaml
```

`--limit 3` at the end takes only three questions, as a first try.
