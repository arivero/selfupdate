# Data of paper 4

Results behind [How Much Fits](../paper4_how_much_fits.md), written by [the programs](../paper4_programs). `fill.py` and `figs.py` there rebuild the paper and its figures from these files.

| File | Content | Used in |
|---|---|---|
| `passages.json` | the 420 SQuAD passages by title and question numbers, their keys, length, and whether the teacher copies them without an error | 2, 4 |
| `capacity.jsonl` | one memory in SmolLM2: passages, units, rank, every second block, the teacher's inputs | 3.1 to 3.3 |
| `capacity_numbered_keys.jsonl` | the first try, with numbers as keys | 2 |
| `lines.json`, `capacity_lines.jsonl` | the invented lines and what GPT-1 and SmolLM2 recite of them | 3.2 |
| `depth_small.jsonl` | the equation in the two small models | 3.2, 3.3 |
| `train_small.jsonl` | training in the two small models | 3.4 |
| `library_recited.json`, `library_answers.json` | the twelve memories: what was recited (the text only where it is wrong), and the 100 questions | 4 |
| `abilities.jsonl`, `switch.json` | what the model can do with a memory off or on, with examples of what it says; the first rule for switching (the final one is in `logs/switch4.log`) | 5 |
| `ask.jsonl` | questions that were never taught | 6 |
| `chain.jsonl`, `chapter_ix_recited.txt` | chapter IX, and the text as the model said it | 7 |
| `train_modes.jsonl` | independent blocks in the small models | 9.3 |
| `rounds.jsonl` | the equation with inputs that are recorded and renewed | 9.3 |
| `one_block.jsonl`, `one_block_eval.jsonl` | SmolLM2 with one block in memory: memory, time, and what the whole model then recites | 9.3, 9.4 |
| `big_block.jsonl` | the memory of one block of Qwen3's shape | 9.4 |
| `sweep_script.jsonl` | `scripts/sweep_blocks.py` on the first half of chapter IX, and the chapter recited with that memory | 9.4 |
| `logs/` | the output of the other programs | |

The passages are from SQuAD 1.1 (CC BY-SA 4.0). The *Quijote* is Project Gutenberg's number 2000.
