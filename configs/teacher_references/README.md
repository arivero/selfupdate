# How well does an untaught model answer with the passage in front of it? (6 to 14 July 2026)

In this project a model is its own teacher: it reads a passage in its prompt, answers, and the same model learns to answer without the
passage. So the teacher sets the limit. A model that does not even copy a line that stands in its prompt has nothing to teach. These files
describe such reference runs, without any training.

## What came out

2,071 questions such as "Do you remember how Machado's ballad goes on after this line?", in Spanish. The model had the line and a few more
around it in its prompt. The score counts the words of the right lines that come back in the right order (questions with gaps are left out):

| Model | Words right | | Model | Words right |
|---|---|---|---|---|
| Gemma 4 31B | 98.9% | | Qwen3-8B | 76.1% |
| Qwen3.6-27B | 97.9% | | Qwen3-4B | 73.1% |
| Gemma 4 26B-A4B | 97.3% | | ALIA-40B | 61.2% |
| Qwen3.6-35B-A3B | 93.9% | | Qwen3-1.7B | 59.4% |
| Qwen3.5-9B | 93.1% | | Mistral-7B-Instruct-v0.1 | 57.5% |
| Qwen3.5-4B | 92.0% | | GPT-OSS-120B | 51.0% |
| Qwen3-14B | 84.1% | | GPT-OSS-20B | 28.7% |

The answers were written with vLLM on 13 and 14 July, all with a tight limit on their length, which hurts models that talk a lot
([benchmark](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/vllm_generation_benchmark.md),
[scoreboard](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/generation_scoreboard.md)). A wrong
answer is often another line of the passage. When the whole poem was in the prompt, even an easy line could be missed
([issues.md](../../issues.md), "Observed RAG failure mode").

With longer pieces of the poem the Qwen3 models from 0.6 to 14 billion parameters did worse: 45 to 67% of the characters were wrong
([EXPERIMENTS.md](../../EXPERIMENTS.md), "Teacher ceilings", 5 July).

## Files

| Files | What they are |
|---|---|
| `teacher_cache_*_v5rs.yaml` | the 2,071 questions of [`examples_v5rs_window.jsonl`](../../data/combined/README.md); they also keep the teacher's states for a later lesson |
| `teacher_ref_*_v4.yaml`, `teacher_ref_alia40b_*` | the older 474 questions of [`examples_v4.jsonl`](../../data/poem/README.md), for ALIA also chapter I of *Don Quijote*. The program that ran them (`teacher_ceiling.py`) was removed on 23 July, and their results with it |

## How to repeat it

For the first group, on a card that holds the model:

```bash
python scripts/build_teacher_cache.py --experiment configs/teacher_references/teacher_cache_qwen35_4b_v5rs.yaml --generation-only
```

This writes the answers and their scores only. Without `--generation-only` it also keeps the states of all blocks.
