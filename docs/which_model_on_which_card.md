# Which model can be taught on which card?

*25 December 2026. Calculated from the published configurations and from two measured runs. The largest model that this
repository has taught on one card so far is Qwen3-30B-A3B, on an RTX 3060 with 12 GB (26 December).*

The usual way of tuning needs the whole model on the card, and room to work. The block-by-block method of this repository
needs one block and room to work. Teacher, student and ordinary text climb through the model together, and every finished
block makes room for the next one.

A third way is left out of the table. Systems such as [LoHan](https://arxiv.org/html/2403.06504) keep the model in main memory
or on SSDs and move every layer to the card and back at every training step. With 256 GB of main memory LoHan tuned a model
with 175 billion parameters on a 16 GB card. The smallest main memory named there is 128 GB. The way described here gets by
with 30 GB, because a block visits the card once for the whole lesson.

Both columns count what tuning needs, and both use weights in 4 bits:

| Machine | Best open model that fits **whole** | Score | Room | Best open model that fits **block by block** | Score | Room | Times larger |
|---|---|---|---|---|---|---|---|
| 12 GB (RTX 3060) | Nanbeige4.3-3B, 4.2 billion | not rated | | Ling 3.3 Flash, 564 billion | 41 | 9 GB | 130 |
| 16 GB (RTX 4060 Ti) | Nanbeige4.3-3B, 4.2 billion | not rated | | Ling 3.3 Flash, 564 billion | 41 | 9 GB | 130 |
| 24 GB (RTX 3090, 4090) | Muse Glimmer 1.5, 30 billion | 31 | 19 GB | Kimi K3.1 Pro, 2.8 trillion, a step in three passes | 43 | 22 GB | 90 |
| 32 GB (RTX 5090) | Muse Glimmer 1.5, 30 billion | 31 | 19 GB | Kimi K3.1 Pro, 2.8 trillion | 43 | 26 GB | 90 |
| 96 GB (RTX PRO 6000) | Mistral 5 Nano, 95 billion | 34 | 53 GB | Kimi K3.1 Pro, 2.8 trillion | 43 | 26 GB | 30 |
| 4 x RTX 4090, 96 GB in all | Mistral 5 Nano, 95 billion | 34 | 53 GB | Kimi K3.1 Pro, 2.8 trillion | 43 | 22 GB per card | 30 |
| 4 x H100, 320 GB in all | Ling 3.3 Flash, 564 billion, very tight | 41 | 302 GB | Kimi K3.1 Pro, 2.8 trillion | 43 | 26 GB per card | 5 |

The score is the Artificial Analysis Intelligence Index as of 23 to 25 December 2026. Kimi K3.1 Pro is the best open model
of that list, so from 24 GB on a larger card, or more cards, cannot add a better model. They add speed. With 3 bits instead
of 4, Muse Glimmer 1.5 misses the 16 GB card by a hair, and the other rows stay the same.

## Where the room goes

[`which_model_on_which_card.py`](which_model_on_which_card.py) has the shapes and the sums.

| Model | One block, 4 bits | Adapters and optimizer | 1,000 tokens on their way back | A full step of 4,400 tokens, all in all |
|---|---|---|---|---|
| Kimi K3.1 Pro | 16.8 GB | 2.4 GB | 1.4 GB | 26 GB |
| Ling 3.3 Flash | 4.1 GB | 1.1 GB | 0.6 GB | 9 GB |
| DeepSeek V4.1 Flash | 7.3 GB | 1.2 GB | 0.8 GB | 13 GB |
| Mistral 5 Nano | 0.7 GB | 1.0 GB | 0.6 GB | 5 GB |
| Muse Glimmer 1.5, dense | 0.3 GB | 0.1 GB | 0.4 GB | 3 GB |

*Block by block* counts one block, adapters on all its matrices (rank 64) and on every expert (rank 8), their gradients and
Adam's two averages in 32 bits, the numbers of the way back in 16 bits, and 1 GB for the rest. A step can be split into
passes of at least 1,000 tokens. *Whole* counts all weights and is made lean, as people do it: adapters of rank 16, in
models with experts on the attention only, and of the way there only the states between the blocks. With adapters on every
expert, Ling 3.3 Flash as a whole would need 76 GB more for them alone.

## What decides instead: time and disk

| Model | Files | 32 passages on one RTX 3060 | RTX 4090 | H100 |
|---|---|---|---|---|
| Ling 3.3 Flash | 567 GB | 10 h | 1.5 h | 15 min |
| DeepSeek V4.1 Flash | 510 GB | (6 h) | 1 h | 10 min |
| Kimi K3.1 Pro | 1.56 TB | does not fit | 6 h | 1 h |
| Muse Glimmer 1.5, dense | 60 GB | 6 h | 1 h | 10 min |

The times are for the training of paper 5: 32 passages, 800 steps per block with about 4,400 tokens each, adapters in the
upper half of the blocks. They come from

    seconds = 4 x steps x tokens per step x parameters that work on a token, in the taught blocks / speed

where the speed is 40% of the card's peak with 16-bit numbers. That share was fitted to Qwen3-1.7B on the RTX 3060 (972 s
calculated, 1,003 s measured). Qwen3-4B, taught afterwards, took 2,523 s where the formula gave 2,507 s. For models with
experts the time is doubled. That factor is a guess until the first large one has run, and so is the assumption that
unpacking 4-bit weights costs little. Four cards are counted as four times as fast, which needs a batch to be split among
them. Reading the files comes on top.

Many of these models have full attention in some blocks only: Kimi K3.1 Pro in 24 of 93, Muse Glimmer 1.5 in 13 of 52, Qwen4
in 10 of 40. A first probe suggests that nearly all that a prompt contributes enters there. If teaching these blocks is
enough, the times shrink accordingly.

## What is still missing

- **Compact weights.** The programs here expand a whole block to 32 bits and keep the way back in 32 bits. For the large
  models the weights would have to stay in 4 bits, with one matrix or expert expanded at a time.
- **Kinds of blocks.** The programs in [`c/`](../c/README.md) know Llama, Qwen3, Qwen3-MoE and Granite-MoE. All leaders of
  the table use other kinds of attention. Each needs its own way there and back through a block. GLM-5.4 (score 37) runs the
  same blocks twice, which the method does not cover at all.
- **Several cards.** Splitting the batch of one block among cards is not written.

Two remarks on the counts. Below 24 GB no model with a score fits as a whole; Nanbeige4.3-3B leads the small ones in the same
site's Progress Index. DeepSeek V4.1 Flash also has 204 GB of tables for groups of words, which two of its blocks look things
up in, and Qwen4 has a similar table. They were left out, because they can stay in main memory or on the disk.

Sources: [Artificial Analysis, open models](https://artificialanalysis.ai/models/open-source),
[its leaderboard](https://artificialanalysis.ai/leaderboards/models) and
[its small models](https://artificialanalysis.ai/models/open-source/tiny); the files of
[Kimi K3.1 Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro),
[Ling 3.3 Flash](https://huggingface.co/inclusionAI/Ling-3.3-flash),
[DeepSeek V4.1 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214),
[Mistral 5 Flash](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) and
[Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview),
[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) and
[Nanbeige4.3-3B](https://huggingface.co/Nanbeige/Nanbeige4.3-3B).
