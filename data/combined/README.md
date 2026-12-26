# 2,071 questions about a ballad and a novel

"Do you remember how Machado's ballad goes on after 'Siendo mozo Alvargonzález,'? Tell me the next line." With questions like this one, in
Spanish, the campaigns from the middle of July to September 2026 tried to teach two texts to language models: *La tierra de Alvargonzález*
and the first four chapters of *Don Quijote*. The main file is `examples_v5rs_window.jsonl`:

| | Next line or sentence | The one before | Gaps to fill | Together |
|---|---|---|---|---|
| The ballad, 716 lines | 1,072 | 239 | 179 | 1,490 |
| *Don Quijote*, 280 sentences | 418 | 93 | 70 | 581 |

Every line of both texts belongs to some answer (`examples_v5rs_window_coverage.json`). The answers themselves are missing on purpose: the
teacher, a model that has the passage in its prompt, writes them, and the student learns from the teacher.

## One line of the file

| Field | What it holds |
|---|---|
| `shared_prefix`, `privileged`, `shared_mid` | the prompt in three pieces. The one in the middle is the passage; the teacher sees it, the student does not |
| `question`, `kind`, `corpus` | the question alone; `next`, `prev` or `cloze` (gaps); `mach` or `quij` |
| `target_lines`, `expected_answer_chars` | where the right answer stands in the text, and how long it is |
| `answer`, `answer_text` | empty here. In the older files of July they hold the text itself |

## The other files

| File | What is different |
|---|---|
| `examples_v5rs_chapter.jsonl` | the passage is the whole chapter, or the whole part of the ballad, instead of a few lines |
| `examples_v5_window.jsonl`, `examples_v5_chapter.jsonl` | the passage comes as the answer of a search tool instead of standing in the system message |
| `examples_v5_smoke.jsonl` | 24 questions of that kind, for a trial |
| `examples_v5rs_window_deciepoch100.jsonl` | 100 questions in the same mixture as the 2,071; the `.manifest.json` tells how they were drawn |
| `examples_v5rs_window_every20th5.jsonl` | every 20th of the 100: the five questions of [paper 5](../../paper/paper5_room_after_all.md), Section 7 |
| `examples_v5rs_window_spec64.jsonl` | 64 questions for the first check of [`spec_verify`](../../configs/experiments/spec_verify/README.md) |
| `examples_v5rs_window_qwen35_4b_score100.jsonl` | the 1,772 questions that Qwen3.5-4B answered without a fault when it had the passage. Unused now |
| `quij_chapter_map.json` | the chapter of each *Quijote* question, for the experimental trainers |
| `examples_v4_ch1.jsonl` | 513 older questions with answers, from [`poem`](../poem/README.md) and [`quijote`](../quijote/README.md). Unused now |

How well untaught models answer with the passage in front of them is in [`teacher_references`](../../configs/teacher_references/README.md),
and what came of the lessons in [`runs`](../../runs/README.md).

This rebuilds the main file in a few seconds, without a graphics card or a model:

```bash
python scripts/build_dataset.py --experiment configs/experiments/data_v5rs_window.yaml
```
