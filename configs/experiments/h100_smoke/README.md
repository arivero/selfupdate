# Does the trainer work, and how fast? (17 to 20 July 2026)

The trainer of version 4.6 teaches every transformer block alone. A block gets the state that the teacher has in front of it and learns to
put out the state that the teacher has behind it; the teacher is the same model with the passage in its prompt. No block waits for another,
so several graphics cards can each take some of them. These files tried that with models from 0.6 to 397 billion parameters, on one to eight
NVIDIA H100 cards with 80 GB. They test the machinery: most of them train for one to three epochs, too few to teach a text.

## What came out

Seconds for one epoch, that is one pass over all 2,071 questions, once the teacher's states are stored
([all measurements](../../../docs/training_pipeline_v4.md#envelope-speed-table-the-speed-proven-deliverable--owner-2026-07-18)):

| Model | One card | Four cards | Eight cards in two computers |
|---|---|---|---|
| Qwen3.6-27B | 214 | 55 | |
| Qwen3.6-35B-A3B | 74.6 | 15.9 | |
| Gemma 4 26B-A4B | not measured | 12 to 14 | |
| Gemma 4 31B | 136 | 30.6 | |
| Qwen3.5-122B-A10B | 202 | 40.0 | 20.3 |
| Qwen3.5-397B-A17B | | | about 36 |

- On one card the blocks come from main memory one after the other. The model with 122 billion parameters has 244 GB, three times what the
  card holds. Waiting for them cost less than 0.3 seconds per epoch.
- Several processes give the same losses as one, and blocks that come and go the same as blocks that stay (Qwen3-0.6B, equal bit for bit).
- The optimizer Adam takes no more time than plain gradient descent.
- DeepSeek-V4-Flash on eight cards failed three times. The causes were found and repaired, but no complete run is recorded.
- One file asked for more. Gemma 4 26B-A4B went through the questions 300 times (`e500`, 18 July) and learned nothing: of the words of
  Machado's poem it recalled 12.3% before and 9.9% afterwards
  ([notebook of these days](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/notebook_2026-07-18.md)).
- `qwen3_0p6b_v4_deployed_5items.yaml` is younger (23 December) and has another question: does this trainer teach a text after all if the
  loss covers every token that the deployed model computes? It was run on 25 December on an RTX 3060, and 3 of 5 answers came back word for
  word ([settings and curve](../../../paper/paper5_data/trainer/README.md)).

## Files

| Files | What they try |
|---|---|
| `base_*.yaml` | the base file of each model; the others are laid over them |
| `qwen3_0p6b_*`, `qwen35_4b_*` | the first tests, with 100 questions: one, two, three and four processes, two computers, other settings of the trainer |
| `m1a` to `m1d` | one lesson in four ways: the teacher calculated anew, stored, stored with Adam, and stored with blocks that come and go |
| `*_ppp1_rotate`, `*_ppp2*`, `*_ppp4*`, `*_ppp5_xnode`, `*_ppp8*` | one, two, four, five and eight cards. [`configs`](../../README.md) explains `store`, `rotate` and `xnode`; `adam` is the optimizer |
| `*_evalin` | the same with all tests after every epoch |
| `*_e40`, `*_e500`, `*_einf` | long runs |
| `delta_cosine_*`, `stoprepro_*`, `deepseek_stage0_test`, `*_probe`, `*_cachebuild` | tests of single functions |

## How to repeat it

The smallest one needs one NVIDIA card. First the teacher answers the 100 questions, then the trainer runs:

```bash
B=configs/experiments/h100_smoke/base_qwen3_0p6b_v4_lora.yaml
X=configs/experiments/h100_smoke/qwen3_0p6b_v4_1proc.yaml
python scripts/build_teacher_cache.py --config $B --experiment $X --coordinated-node-cache
python scripts/train.py --config $B --experiment $X
```

The large ones need four or eight cards with 80 GB and the teacher's recorded answers (`runs/vllm_h100`), which are not in the repository.
[`scripts/spec_g26b_a4b_campaign.sbatch`](../../../scripts/spec_g26b_a4b_campaign.sbatch) shows the whole way for one model: answers written
with vLLM, then the teacher's states, then the training. Today's trainer refuses the DeepSeek file, because it trains one question at a time
without saying that this is intended (`train.v4_allow_micro_batch_1`).
