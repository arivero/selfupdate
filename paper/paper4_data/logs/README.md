# What the programs of paper 4 printed (24 and 25 December 2026)

[Paper 4](../../paper4_how_much_fits.md) asks how much text fits into a *memory*: a change of the weights that is solved or trained for one
block after the other and can be switched on and off. The larger results are in the tables [one folder up](../README.md). The logs here are
the output of the shorter programs, as it came. `fill.py` takes several numbers of the paper directly from them.

All of them belong to SmolLM2-135M-Instruct, except `lines_g300.log` (GPT-1). The programs are in
[`paper4_programs`](../../paper4_programs/README.md), which also says how to run them.

| Logs | Program | What they show | Section |
|---|---|---|---|
| `copy1`, `copy2` | `copyprompt.py`, `copyprompt2.py` | how well the model copies a text that stands in its prompt. With three examples before it, 40 of 48 passages come out whole, and 5 without | 2 |
| `diag` | `diag.py` | by what should a text be called? By number it recites 0 of 16, by its first five words 14, by a question about it 14 | 2 |
| `validate` | `validate.py` | the solver on the 16 passages of paper 3: 15 or 16 recited | 2 |
| `lines_g300`, `lines_s300` | `lines.py` | 300 invented lines in one memory: GPT-1 recites 183, SmolLM2 239 | 3.2 |
| `robust_q`, `robust_q2` | `robust.py` | a memory solved in 32 bits and used in 16 (Table 3) | 3.5 |
| `protect`, `protect2` | `protect.py` | how much ordinary text changes while a memory is on | 3.5 |
| `lib_recite`, `lib_whose`, `lib_whose2`, `lib_find`, `lib_read` | `library.py` | twelve memories with 366 passages: 344 recited, the right memory chosen for all 366, 71 of 100 questions answered (Table 4) | 4 |
| `switch`, `switch3`, `switch4`, `switch5` | `switch.py` and others | when should a memory go on by itself? `switch` has the first rule, `switch4` the final one: 173 of 174 right requests and none of the ordinary ones. The output of `switch2.py` was not kept | 5 |
| `q9_parts`, `q9_solve1`, `q9_solve2`, `q9_chain1`, `q9_chain2` | `quijote.py` | chapter IX of *Don Quijote* from one request. With one memory the recitation loses its way (632 of 1,978 words right), with two it is identical to the source | 7 |
| `r32_solve0`, `r32_solve1`, `r32_recite` | `solve_block_memory.py`, `recite_text.py` | the same with the programs in [`scripts`](../../../scripts/README.md): identical again | 7 |
| `r32_recite_firstrule` | `recite_text.py` | an earlier try that failed: it chose a wrong memory and skipped 662 words | 7 |
| `one_block_sweep` | `one_block.py` | 16 passages taught with one block in memory at a time: at most 189 MB, 2,791 seconds, all 16 recited | 9.4 |
| `one_block_sweep_teacher`, `one_block_sweep_noise`, `one_block_apart40` | `one_block.py` | the same with blocks that learn independently of each other: none recited | 9.3 |

How many passages the four `one_block` runs recite is in [`one_block_eval.jsonl`](../one_block_eval.jsonl). `bits.log` (`bits.py`, Section
9.6) says how hard the 32 passages are to guess for the untouched model: 4.6 bits for each token.
