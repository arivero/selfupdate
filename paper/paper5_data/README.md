# Data of paper 5

Results behind [Room After All](../paper5_room_after_all.md), written by [the programs](../paper5_programs) on one RTX 3060. `tables.py`, `table4.py` and `figs.py` there rebuild the tables and figures from these files.

| File | Content | Section |
|---|---|---|
| `capacity.jsonl` | memories solved with the equation: passages, rank, weight of ordinary text, blocks used, what is recited | 3, 4, 6 |
| `train.jsonl` | memories trained one block after the other | 5 |
| `damage.jsonl` | what the models can do with each memory on, with examples of what they say; also the adapters of the repository's trainer | 4, 5, 7 |
| `recite_check.txt` | seven memories checked by letting the whole model write freely | 3, 4 |
| `damage_unprotected.jsonl` | 15 of these memories measured once more: `reading_new` and `copy_new` count only the tests whose texts stand in no protected ordinary text | 2 |
| `questions.jsonl` | new questions about the taught texts, asked in five ways | 9 |
| `attends_*.json` | for each layer: attention to the text in the prompt, what the layer takes from it and has learned of it, and the passages recited if the text is hidden in some layers | 6 |
| `reach.txt` | the same first question for models in which only some layers see far (Gemma 3 270M, Qwen3.5-0.8B) | not in the paper |
| `weave.jsonl`, `pairs.jsonl` | SmolLM2 taught in pairs of layers, with all controls, and the last two layers of Qwen3-0.6B alone | not in the paper |
| `reach_train.jsonl` | Gemma 3 270M, taught in its long-range blocks only, in the others only, and in all | not in the paper |
| `knockout.jsonl` | which blocks a text needs: one MLP switched off at a time | not in the paper |
| `switch.jsonl` | the rule that switches a memory on, tried on 604 ordinary requests | 10 |
| `scan_*.json` | the passages of paper 4 that the teacher copies without an error | 2 |
| `trainer/` | the settings, the curve and the scores of the written experiment | 7 |
| `told/one_nap.jsonl` | Qwen3-4B and Qwen3-14B, taught 32 passages first, then told 24 facts in one nap: where the memory sits, what keeps the lesson, what the model still answers | not in the paper, see [EXPERIMENTS.md](../../EXPERIMENTS.md) |
| `told/room.jsonl` | how much Qwen3-4B still learns if more and more text has to stay exactly as it is | see [EXPERIMENTS.md](../../EXPERIMENTS.md) |
| `told/other_settings.jsonl` | told facts asked under another system prompt, after a greeting and after another question | paper 6, Table 8 |
| `told/texts.jsonl` | SQuAD's questions to a model that was told the passages: `alone` before, `in_the_prompt`, `told`; `need` is how many it answers with the passage and not without it | paper 6, Section 8 |
| `told/day_and_night.jsonl` | the same 24 facts told by day and taught slowly at night | paper 6, Section 8 |
| `told/both_halves_whole_matrices.jsonl` | the same facts in Qwen3-0.6B and 1.7B with whole matrices and weights that were not rounded: MLP, attention or both | not in the paper, see [EXPERIMENTS.md](../../EXPERIMENTS.md) |

If a memory appears twice in a file, the later row counts. `job` names are explained in the programs' README: `32r256u0.1` is 32 passages, rank 256 and ordinary text at weight 0.1. `32s1000r64u1n` is 32 passages, 1,000 training steps per block, rank 64, weight 1 and the taught requests' neighbours protected.

The passages are from SQuAD 1.1 (CC BY-SA 4.0).
