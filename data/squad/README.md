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
| `chats_smollm2.txt` | 260 others | one per passage, with SmolLM2-135M-Instruct's own answer, right or wrong | the conversations themselves: ordinary text for `solve_block_memory.py` to protect |
| `questions600.jsonl` | none | 600 short questions about 47 articles, none of them in our tests | the form `say --requests` reads. A model answers them itself, and `say --learn` then protects these answers, right or wrong, while it is told facts |

`chats_smollm2.txt` holds its 260 conversations twice, because the solver takes
its windows from the second half of a file. One of them is about passage 15 of
`recite16.jsonl`, which we noticed only afterwards. None of the windows drawn by
the commands in the paper contains it.
