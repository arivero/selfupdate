# SQuAD excerpts

Passages and questions from the development set of SQuAD 1.1 (P. Rajpurkar et
al., 2016, https://rajpurkar.github.io/SQuAD-explorer/), licensed CC BY-SA 4.0.
The passages come from English Wikipedia. Used in
[paper 3](../../paper/paper3_recite_then_read.md) and by
`scripts/rag_to_memory.py`.

| File | Passages | Questions | Added by us |
|---|---|---|---|
| `recite16.jsonl` | 16, each repeated exactly by SmolLM2-135M-Instruct when it has it in the prompt | 38, all answered correctly by that model with the passage | `topic` |
| `questions32.jsonl` | 32; the first 16 are set A, the rest set B | 32 to teach, 47 that are never taught | `teach`, `reworded` |
| `passages32.jsonl` | 32, of which 4 are also in the files above; 2,910 tokens for SmolLM2: the lesson of papers 5 and 6 and of nearly all experiments with [`c/sweep`](../../c/README.md) | none | `key`, the request that shall bring the passage back |
| `squad_questions183.jsonl` | the 32 of `passages32.jsonl` (`passage` counts from 0) | all 183 that SQuAD has about them, with every accepted answer | none; the test in [`tell_texts.py`](../../paper/paper5_programs/tell_texts.py) |
| `close_names.txt` | the 32 of `passages32.jsonl`, by the words with which a request names them | none | five other beginnings for each, written by us, that go along with the true one for up to four words and then elsewhere. No passage belongs to them. A lesson protects requests for them, so that a model learns which name is meant |
| `passages32_final.jsonl` | 32 others from 32 articles, drawn by rule on 28 December 2026 (70 to 130 tokens, none of the 300 passages that any lesson, protection or test had used) | all 154 that SQuAD has about them | `key`; for the final experiment of paper 6, see below |
| `close_names_final.txt` | the same 32, by their names | none | look-alikes, as above |
| `exam_final.json` | the same 32, by their names | 120 common questions with answers | the sealed exam, opened on 28 December 2026: 8 system prompts, 8 openings, 8 earlier exchanges, 8 wordings of the request, 160 look-alikes, 40 instructions, 40 other names; see below |
| `exam_second.json` | the 32 of `passages32.jsonl`, by their names | none | the second sealed exam, opened on 29 December 2026: 16 system prompts, 16 openings, 16 earlier exchanges, 16 wordings of the request, 160 look-alikes; see below |
| `chats_smollm2.txt` | 260 others | one per passage, with SmolLM2-135M-Instruct's own answer, right or wrong | the conversations themselves: ordinary text for `solve_block_memory.py` to protect |
| `questions600.jsonl` | none | 600 short questions about 47 articles, none of them in our tests | the form `say --requests` reads. A model answers them itself, and `say --learn` then protects these answers, right or wrong, while it is told facts |

**The sealed exam** (`exam_final.json`). The final experiment taught the 32 passages of `passages32_final.jsonl` to Qwen3-14B and asked for them in settings that nobody had seen while the lessons were tuned. GPT-6.3-Astra wrote these settings, 160 look-alikes, 120 common questions and 40
instructions on 28 December 2026. A program checked their form, and nobody read them before all answers were there. Since 3:57 of that day this page has had the SHA-256 fingerprint of the file,
`05a09acc1674d11cc625dba18637383faa7dfeb88a72f6c21749bca350f87d49`, and `sha256sum exam_final.json` gives the same. [`exam.py`](../../paper/paper6_programs/exam.py) makes the 912 requests from it (`build`) and counts (`judge`). The answers of the three models are in
[`paper6_data`](../../paper/paper6_data/README.md), and [EXPERIMENTS.md](../../EXPERIMENTS.md#the-final-experiment-what-came-out-28-december-2026-evening) tells what came out. The exam is open now, so its settings serve for development only.

**The second sealed exam** (`exam_second.json`) asks for the 32 passages of `passages32.jsonl`. A Claude Fable 5.2 wrote it on 28 December 2026 without knowing our lessons or the first exam. A program checked its form, and nobody read it before the last of four models had answered on 29 December. Its SHA-256 fingerprint,
`9d78884287b758c1a3e31c0c2fd7cf7614f4b7a5f38f4a149c1a30c2bfe9c67b`, stands in [EXPERIMENTS.md](../../EXPERIMENTS.md#the-final-experiment-what-came-out-28-december-2026-evening) since the evening of 28 December. `exam.py build` makes 512 requests from the file: 192 for the taught passages and 320 for look-alikes. The largest model had
352 of them, without the look-alikes in new settings. Counts and answers are in [`paper6_data`](../../paper/paper6_data/README.md).

`chats_smollm2.txt` holds its 260 conversations twice, because the solver takes
its windows from the second half of a file. One of them is about passage 15 of
`recite16.jsonl`, which we noticed only afterwards. None of the windows drawn by
the commands in the paper contains it.
