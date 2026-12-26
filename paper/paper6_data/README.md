# Data of paper 6

| File | Content |
|---|---|
| `runs.jsonl` | One line for each run behind the tables and numbers of [paper 6](../paper6_larger_than_the_card.md): its place there, the settings, what is recited (`exact` of `texts`, `tokens_right`), how far the last block's states are from the teacher's (`left_last`), how much ordinary text moved, seconds, card memory in GB, and the damage tests |
| `needs.json` | What other methods need on the card, with the pages where their documentation says so (Figure 1) |

The runs were made with [`c/sweep`](../../c/README.md), whose guide explains the settings. The programs around it (requests, questions, the baked
system prompt) are in [`paper5_programs`](../paper5_programs/README.md), the figure in [`paper6_programs`](../paper6_programs/figs.py).
Still missing here, because they were printed and not stored, are the counts of Table 4 and the line "at the end" of Table 2. Both are being measured again.
