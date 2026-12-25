# Programs of paper 4

These are the experiment programs behind [How Much Fits](../paper4_how_much_fits.md). They run on a CPU with 8 GB of memory. They are written for these experiments only; the reusable part is [`scripts/recite_text.py`](../../scripts/recite_text.py). The end-to-end rules in `train_small.py` and `one_block.py` are comparisons and must not go to `lwteacher`.

```bash
export PAPER4_WORK=/some/folder     # results and memories
export SMOLLM2=/path/to/SmolLM2     # made by ../paper3_programs/smollm2/get_model.py
export GPT1_DIR=/path/to/gpt1       # see ../paper3_programs/gpt1/README.md
```

| Program | What it does | Section |
|---|---|---|
| `mem.py`, `teach.py` | the equation in 32-bit arithmetic, memories that go on and off, the better teacher | 2 |
| `prep.py SCAN.json`, `mark.py`, `keys.py` | the 420 passages, their keys, and which of them the teacher copies without an error (`SCAN.json` comes from `../paper3_programs/smollm2/scan.py`) | 2 |
| `copyprompt.py`, `copyprompt2.py` | how well the model copies, by prompt | 2 |
| `diag.py` | numbers, first words or a question as key | 2 |
| `validate.py R16.rec.json` | this solver on paper 3's 16 passages | 2 |
| `capacity.py N,.. CONFIG,..` | one memory of N passages; `r256` rank, `m768` units, `s0` every second block, `t576` the teacher's inputs, `r576u0.1` ordinary text protected | 3 |
| `g1.py`, `lines.py filter`, `lines.py gpt1 N,.. r768`, `lines.py smollm2 N,.. r576` | the same invented lines in two models | 3.2 |
| `depth_small.py` | 4 against 8 blocks, both input rules, half width, every second block | 3.2, 3.3 |
| `train_small.py BLOCKS FACTS RULE STEPS` | training instead of the equation; RULE is `own`, `teacher` or `e2e` | 3.4 |
| `library.py solve`, `recite`, `whose`, `whose2`, `find`, `read`; `bm25.py` | twelve memories, in this order; `NQ=100` for `find` and `read`; ordinary word search on the same questions | 4 |
| `robust.py quijote`, `protect.py` | 16-bit arithmetic, and what a memory does to ordinary text | 3.5 |
| `abilities.py off,32:0:0,32:1:384`, `abilities_e2e.py ADAPTER R8.rec.json` | what the model can still do with a memory off or on (passages : weight : windows of ordinary text), and with paper 3's end-to-end adapter | 5 |
| `switch.py`, `switch2.py` to `switch5.py` | when should a memory be on? `switch4.py` has the final rule | 5 |
| `ask.py 0,1 0,1,2,4` | questions that were never taught | 6 |
| `quijote.py parts IX`, `solve IX 2 256`, `chain IX 2 256 surest` | chapter IX | 7 |
| `train_modes.py BLOCKS FACTS MODE STEPS [SEED]` | how independent can the blocks be? MODE is `seq` (one after the other), `rounds:R` (apart, with recorded inputs) or `noise:S` (apart, on the teacher's states with noise) | 9.3 |
| `rounds.py N ROUNDS [keep]` | the equation in all blocks at the same time, with recorded inputs that are renewed; `keep` holds the rows of all rounds | 9.3 |
| `one_block.py apart N STEPS RANK LR K`, then `eval_one_block.py apartK N` | training all blocks of SmolLM2 at the same time, with inputs recorded K times | 9.3 |
| `one_block.py sweep N STEPS RANK LR`, `one_block.py equation N`, then `eval_one_block.py sweep N` | SmolLM2 taught with one block of it in memory at any time, then all blocks put together. With `RULE=teacher` or `RULE=noise:0.1` in the environment the blocks are independent (evaluate `sweep_teacher`, `sweep_noise0.1`) | 9.3, 9.4 |
| `one_block.py whole N STEPS RANK [checkpoint]` | the memory of ordinary end-to-end training, for comparison only | 9.4 |
| `big_block.py` | the memory of one block with Qwen3's shape and random weights | 9.4 |
| `bits.py` | bits per token of the passages for the untouched model | 9.6 |
| `figs.py`, `fig_sweep.py`, `fig_errors.py`, `fill.py`, `build.sh IN.md OUT.pdf` | the figures, the paper's numbers, the PDF | |

`base8/` is the 8-block model, made by `../paper3_programs/small_models/pretrain.py 8 5000 base8`; the 4-block model is in that folder. The results of the runs in the paper are in [`../paper4_data`](../paper4_data).
