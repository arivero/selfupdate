# Data of paper 6

| File | Content |
|---|---|
| `runs.jsonl` | One line for each run behind the tables and numbers of [paper 6](../paper6_larger_than_the_card.md): its place there, the settings, what is recited (`exact` of `texts`, `tokens_right`), how far the last block's states are from the teacher's (`left_last`), how much ordinary text moved, seconds, card memory in GB, and the damage tests |
| `questions.jsonl` | Questions about the passages to Qwen3-14B in 4 bits: `alone` without the passage, `shown` with it in the prompt, `told` with it in the conversation, `taught` from the memory; `need` counts those that the untouched model answers only with the passage, and `parts_recited` the passages that the packed file writes freely without an error |
| `steps_and_rates.jsonl` | 56 lessons of SmolLM2-135M with 32 passages, in 29 settings: passages and pieces of ordinary text in a step, steps, learning rate, seed; `distance` is steps × rate, `work` the number of texts seen in all (1 = 16 and 8 in a step, 400 steps). Drawn by [`steps_and_rates.py`](../paper6_programs/steps_and_rates.py), told in [EXPERIMENTS.md](../../EXPERIMENTS.md) |
| `steps_and_rates_4_bits.jsonl` | The same for 12 lessons whose blocks were rounded to 4 bits on the way |
| `settings.jsonl` | The table in Section 4: in which settings the 32 passages come back after lessons with one to eight fixed settings and from the pool ([`settings.py`](../paper6_programs/settings.py)): whole passages and words alike, and the harm |
| `elsewhere.jsonl` | What three lessons of Qwen3-0.6B do to 134 common questions and 40 requests for unknown passages in five settings ([`elsewhere.py`](../paper6_programs/elsewhere.py)): right answers before and after, answers in the same words, and how often a taught text came instead |
| `epochs/` | The change of every layer and matrix after each 20 steps, for lessons that taught all layers (`upper`: the upper half only). The names say model, number of passages, and whether every layer was rounded to 4 bits on the way (`only_similar_requests`, `only_4_bits`, `neither`: with these settings of the large lessons alone; `final_one_request`, `final_eight_settings`: the two last lessons for Qwen3-14B, with other passages and adapters of rank 128; `eight_settings`: Qwen3-32B); columns as `sweep` writes them (`epochs.tsv` in the [guide](../../c/README.md)) |
| `parallel.jsonl` | Eight lessons of Qwen3-0.6B: all layers at once, one after the other, and joined by equations; the error behind every layer (drawn by [`inputs_figure.py`](../paper6_programs/inputs_figure.py)) |
| `exam.json` | What the sealed exam of 28 December 2026 gave, all counts, with the predictions ([`exam.py`](../paper6_programs/exam.py)) |
| `exam_answers_never_taught.jsonl`, `..._one_request.jsonl`, `..._eight_settings.jsonl` | The 912 answers of the three models, in the order of the requests that `exam.py build` makes from [`exam_final.json`](../../data/squad/README.md) |
| `pool2/` | Settings for lessons, written by Claude Sonnet 5.6 and Claude Haiku 5.5 without any knowledge of ours or of the exam: 219 wordings of the request, 132 system prompts, 115 openings, 157 earlier exchanges; with the assignment (`brief.md`) and the program that checked the form. `POOL="sonnet.json haiku.json" settings.py lesson free8` deals them out |
| `needs.json` | What other methods need on the card, with the pages where their documentation says so (Figure 1) |

The runs were made with [`c/sweep`](../../c/README.md), whose guide explains the settings. The programs around it (requests, questions, the baked
system prompt) are in [`paper5_programs`](../paper5_programs/README.md), the figure in [`paper6_programs`](../paper6_programs/figs.py).
Still missing here, because they were printed and not stored, are the counts of the table in Section 6 (a system prompt in the weights). They are being measured again.
