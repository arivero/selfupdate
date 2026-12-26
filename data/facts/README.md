# Invented facts

`told.jsonl`: 24 facts that no model can know, because they are made up, each with three test questions and the words that a right answer must contain (any one of them is enough). Some facts resemble each other on purpose: two ferries from the same port, two winners of the same tournament, two mountains with similar names.

`told_with_questions.jsonl`: the same with learning questions and answers that Qwen3-1.7B (4 bits) wrote with [`tell_data.py`](../../paper/paper5_programs/tell_data.py). Test questions that it happened to write word for word were thrown away.

The facts and the test questions were written for this repository on 26 December 2026.
