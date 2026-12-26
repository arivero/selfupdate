# Does the trainer compute the same model as the program that wrote the answers? (19 and 20 July 2026)

For the large models the teacher's answers were written with vLLM, a program made for fast answers. The trainer then computes the teacher's
states itself, with the Transformers library. If the two did not agree about the model, every lesson would start from wrong states. So the
trainer read all 2,071 answers and was asked at every token which one it would have written. The folder is named after *speculative
decoding*, where one model checks the words that another one proposes.

## What came out

| Model | Same token | Whole answers the same | Tokens compared |
|---|---|---|---|
| Qwen3.6-27B | 99.95% | 98.6% | 70,807 |
| Gemma 4 31B | 99.93% | 97.4% | 78,810 |
| Qwen3.6-35B-A3B | 99.78% | 92.6% | 74,176 |
| Qwen3.5-122B-A10B | 99.66% | 89.5% | 101,091 |
| Gemma 4 26B-A4B | 99.53% | 85.7% | 90,387 |

- With one, two and four cards these numbers are the same to the last digit, for all five models. How the blocks are shared out does not
  matter.
- In the last three models a router sends each token to a few of many small experts. They differ from vLLM more often, Gemma 4 26B-A4B
  mostly at the beginning of an answer. The notes explain it with rounding: in 16 bits a small difference can send a token to another
  expert.
- Qwen3.5-397B-A17B on eight cards agreed in 97.2% of the places. It had been given the answers of the 122B model, so this only says how
  much the two models have in common.
- Qwen3.5-0.8B was taken out of the comparison. Where it disagreed with vLLM it was sure of its own word, so rounding does not explain it.

The [full record](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/runs/spec_verify/RESULTS.md) with all
errors on the way was removed from the branch on 23 July and stays in its history.

## Files

| Files | What they are |
|---|---|
| `base_MODEL_v4_spec.yaml` | the model, the 2,071 questions and the recorded answers. In four of them the notes at the top were copied from the file of the 0.8B model and do not apply |
| `MODEL_v4_spec_ppp4.yaml`, `..._ppp2.yaml` | four and two cards, each with its own share of the blocks |
| `..._ppp1_agpuh...yaml` | one card. The models do not fit on it, so their blocks come from main memory one after the other. The plain `..._ppp1.yaml` files of the four smaller ones ran out of memory |
| `..._ppp8*.yaml` | eight cards in two computers |
| `..._gpu23.yaml` | the same as `ppp2`, on two other cards of the computer |
| `qwen35_4b_v4_nosync_*.yaml` | one process against three, after waiting times had been taken out of the training loop |

## How to repeat it

It takes one to four H100 cards (80 GB) and the recorded answers in `runs/vllm_h100`, which are not in the repository.
`scripts/benchmark_vllm_generation.py` writes such answers. With them:

```bash
B=configs/experiments/spec_verify/base_27b_v4_spec.yaml
X=configs/experiments/spec_verify/27b_v4_spec_ppp4.yaml
python scripts/build_teacher_cache.py --config $B --experiment $X --index-only --coordinated-node-cache
scripts/launch_v4_stages.sh $B $X
```

The score is `teacher_argmax_acceptance` in the `metrics.jsonl` of the last stage, `teacher_exact_seq_rate` the share of whole answers.
