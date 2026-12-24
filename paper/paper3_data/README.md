# Data behind paper 3

One JSON object per line in every `.jsonl` file.

| File | Content |
|---|---|
| `smollm2_scores.jsonl` | Every scored run on SmolLM2-135M-Instruct. `kind` is `q` (questions taught, sets A and B) or `r` (recitation taught, the first 4 to 16 passages of `data/squad/recite16.jsonl`). Pairs are `[right, asked]`. `answers` lists the answers in the order of `data/squad/questions32.jsonl`. |
| `smollm2_training.jsonl` | Block-local training, pass by pass: share of the starting loss left, mean over blocks and in block 12, and the trainer's own count of exact answers. `R8` is the first 8 passages. The `nmse` rows are the comparison of Section 3.4. |
| `repeat_table5.json` | The last row of Table 5 once more, with the commands of step 8 of the [experiment prompt](../../docs/deployed_view_experiment_prompt.md), on another processor. |
| `first_token.json` | Size of the states after every block, averaged over the 16 prompts of set A (Figure 1). |
| `reading_test.json` | 200 random SQuAD questions with and without the passage. |
| `small_models.json` | The small models of Table 2 and Section 3.2, with the runs that compare the two normalizations. Curves are `[pass, facts recited of 48]` and `[pass, share of the starting loss]`. |
| `gpt1_solver.jsonl`, `gpt1_training.jsonl` | The GPT-1 runs of Tables 2 and 3. `exact` is the share of lines recited, `left` the share of the starting loss, `kl` and `agree` the change on ordinary text. They come from a separate program, because this repository's trainer does not support GPT-1; it is on the branch `paper3-programs`. Runs on only some of the blocks are left out, as this branch's rules ask. |

Tags in `smollm2_scores.jsonl`:

- `untouched`: the model as published. Keys ending in `_open`, and `open`, are its scores *with* the passage.
- `solved-free`: `scripts/solve_block_memory.py`, rank 256, ordinary text protected with weight 0.01 only (Table 5).
- `solved-chats`: the same, question-and-passage chats and WikiText protected with weight 0.3 (Table 4). `-rank64` uses that rank instead.
- `solved`: the same script with its defaults (WikiText and Don Quijote protected with weight 0.1). Layout `after` puts the passage after the question.
- `solved-independent`: `--inputs teacher`, every block solved on its own.
- `block-local`: `scripts/train.py`, 400 passes, `row_nmse`, rank 256, learning rate 3e-4.
- `end-to-end`: the control, 60 updates of ordinary distillation. Its code is on the branch `paper3-programs`, because the rules of `lwteacher` allow no such training.
- `end-to-end-check`: the adapter of set A scored once more on another processor. One recited answer and one reading question changed, so differences of one or two answers mean nothing.

In the recitation runs `direct` counts questions asked without reciting, and `on`
and `off` recite-then-read with the memory on or off while reading. When the
untouched model has to find the passage, `found_by_topic` and `found_by_text`
count the right passages and `chain_by_topic` and `chain_by_text` the right
answers; `by_text` means after looking through all recitations.

Keys of the GPT-1 files: `n` is the number of lines and `exact` the share of them
recited. In `gpt1_solver.jsonl`, `law` is `own` (each block reads what the blocks
below it produce) or `teacher` (v4.6's rule), `mu` the protection weight, and
`rank` the rank of the change (full, 768, where it is missing). In
`gpt1_training.jsonl`, `rule` is `new` (all tokens in the loss), `old` (answer
tokens only), `own` (all tokens, own inputs) or `e2e` (end-to-end), and `hist` is
the course of the run.
