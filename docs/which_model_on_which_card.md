# Which model can be taught on which card?

*25 December 2026. Calculated from the published files and from two measured runs. The largest model that this
repository has taught on one card so far is Qwen3-4B, on an RTX 3060 with 12 GB.*

The usual way of tuning needs the whole model on the card, and room to work. The block-by-block method of this repository
needs one block and room to work. Teacher, student and ordinary text climb through the model together, and every finished
block makes room for the next one.

| Machine | Best open model that fits **whole** (parameters) | Score | Best open model that fits **block by block** (parameters) | Score | Times larger |
|---|---|---|---|---|---|
| 12 GB (RTX 3060) | Nanbeige4.3-3B (4.2 billion) | not rated | DeepSeek V4.1 Flash (552 billion) | 40 | 130 |
| 16 GB (RTX 4060 Ti) | Nanbeige4.3-3B (4.2 billion) | not rated | Ling 3.3 Flash (560 billion) | 41 | 130 |
| 24 GB (RTX 3090, 4090) | Muse Glimmer 1.5 (30 billion) | 31 | Kimi K3.1 Pro (2.8 trillion) | 43 | 90 |
| 32 GB (RTX 5090) | Muse Glimmer 1.5 (30 billion) | 31 | Kimi K3.1 Pro (2.8 trillion) | 43 | 90 |
| 96 GB (RTX PRO 6000) | Mistral 5 Nano (95 billion) | 34 | Kimi K3.1 Pro (2.8 trillion) | 43 | 30 |
| 4 x RTX 4090, 96 GB in all | Mistral 5 Nano (95 billion) | 34 | Kimi K3.1 Pro (2.8 trillion) | 43 | 30 |
| 4 x H100, 320 GB in all | Mistral 5 Flash (422 billion) | 37 | Kimi K3.1 Pro (2.8 trillion) | 43 | 7 |

The score is the Artificial Analysis Intelligence Index as of 23 to 25 December 2026. Kimi K3.1 Pro is the best open model
of that list, so from 24 GB on a larger card, or more cards, cannot add a better model. They add speed.

## What decides instead: time and disk

| Model | One block, as published | Files | 32 passages on one RTX 3060 | RTX 4090 | H100 |
|---|---|---|---|---|---|
| DeepSeek V4.1 Flash | 7 GB | 510 GB | 6 h | 1 h | 10 min |
| Ling 3.3 Flash | 8 GB | 567 GB | (10 h) | 1.5 h | 15 min |
| Kimi K3.1 Pro | 17 GB | 1.56 TB | does not fit | 6 h | 1 h |
| Muse Glimmer 1.5, dense | 1.1 GB | 60 GB | 6 h | 1 h | 10 min |

The times are for the training of paper 5: 32 passages, 800 steps per block with about 4,400 tokens each, adapters in the
upper half of the blocks. They come from

    seconds = 4 x steps x tokens per step x parameters that work on a token, in the taught blocks / speed

where the speed is 40% of the card's peak with 16-bit numbers. That share was fitted to Qwen3-1.7B on the RTX 3060 (972 s
calculated, 1,003 s measured). Qwen3-4B, taught afterwards, took 2,523 s where the formula gave 2,507 s. For models with
experts the time is doubled. That factor is a guess until the first large one has run. Four cards are counted as four times
as fast, which needs a batch to be split among them. Reading the files comes on top.

## What is still missing

- **Room.** The table counts a block in the 4 or 8 bits of its files, plus about 3 GB to work in. The programs here
  expand a whole block to 32 bits. For the large models they would have to keep it as it is and expand one expert at a time.
- **Kinds of blocks.** The programs in [`c/`](../c/README.md) know Llama, Qwen3, Qwen3-MoE and Granite-MoE. All leaders of
  the table use other kinds of attention. Each needs its own way there and back through a block. GLM-5.4 (score 37) runs the
  same blocks twice, which the method does not cover at all.
- **Several cards.** Splitting the batch of one block among cards is not written.

## How "fits" was counted

*Whole*: the smallest published files of the model, with a quarter of the card left for tuning, or less where the model is
sparse. Muse Glimmer 1.5 has 17 GB in 4 bits, Mistral 5 Nano 63 GB, Mistral 5 Flash 258 GB. Below 24 GB no rated open model fits;
Nanbeige4.3-3B leads the small models in the same site's Progress Index. *Block by block*: the files divided by the number of
blocks, which is close, since the token vectors are a small part.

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
