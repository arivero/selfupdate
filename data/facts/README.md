# Invented facts

`told.jsonl`: 24 facts that no model can know, because they are made up, each with three test questions and the words that a right answer must contain (any one of them is enough). Some facts resemble each other on purpose: two ferries from the same port, two winners of the same tournament, two mountains with similar names.

`told_with_questions.jsonl`: the same with learning questions and answers that Qwen3-1.7B (4 bits) wrote with [`tell_data.py`](../../paper/paper5_programs/tell_data.py). Test questions that it happened to write word for word were thrown away.

`told_diary_qwen3_14b.jsonl`: the diary of Qwen3-14B (4 bits) after it was told the 24 facts with `say --learn --diary`: 331 questions that it asked itself, its answers, and the fact behind each (`hidden`). With it other models and settings can be compared on the same practice (`FROM=` in [`tell_test.py`](../../paper/paper5_programs/tell_test.py)).

`conversation.jsonl`: 48 messages as a person would write them, for `say --listen`. In 24 of them one of the facts comes up in passing (`holds`), beside a question about something else. The other 24 hold nothing worth remembering.

`about_me.jsonl`: eight messages in which a person, also invented, speaks of himself or herself, each with two questions in the first person ("What is my dog called?").

The facts and the test questions were written for this repository on 26 December 2026, the conversation a day later.
