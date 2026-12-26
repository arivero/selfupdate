# Can a model recite after forty epochs? (20 July 2026)

Every transformer block learned alone to put out what the teacher puts out at the same place; the teacher is the same model with the passage
in its prompt. The lesson had 2,071 questions about Machado's *La tierra de Alvargonzález* and the first four chapters of *Don Quijote*.
Would the model answer them without the passage after 40 epochs?

## What came out

It did not. The blocks came closer to their targets, and the model recalled as little as before.

| Model, optimizer | Error of the blocks, first to last epoch | Words recalled without the passage, before and after | Benchmark, before and after |
|---|---|---|---|
| Gemma 4 26B-A4B, plain gradient descent | not noted | 14.9%, 13.5% | 30.0, 30.7 |
| Gemma 4 26B-A4B, Adam | not noted | 14.9%, 13.3% | 30.0, 32.3 |
| Qwen3.6-27B | 29.9% less | 15.9%, 15.9% | 66.3, 66.3 |
| Gemma 4 31B | 15.7% less | 16.8%, 16.3% | 32.0, 32.0 |
| Qwen3.6-35B-A3B | 31.4% less | 14.3%, 14.9% | 63.7, 63.3 |

The words recalled are the mean over three texts with few questions each, so small differences mean little. The benchmark is the mean of
ARC-Easy, ARC-Challenge and HellaSwag with 100 questions each. For Qwen3.5-122B-A10B only the settings are here, and no result is recorded.

**One reason was found the same day.** In this lesson each block starts from the teacher's state, and the teacher has already read the
passage. The model in use has not. At the last block of Gemma 4 31B the two states differ by 93% of their size, and the error under real
conditions is 14 times the one that the training sees
([audit](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/campaign40_context_leak_report.md)).
[Paper 3](../../../paper/paper3_recite_then_read.md) found more in December: every token that the model in use computes has to count in the
lesson, the question as well as the answer, and the error has to fall to a few per cent of its start.

**Another measure for the error?** Five files change how the distance to the teacher is measured (12 epochs, Gemma 4 26B-A4B). The angle
between the states (`cosine`) brought nothing: 14.9% of the words before, 14.3% after. Comparing the words that each block would choose
(`lens_kl`) destroyed the model: 0.2% of the words, and a small benchmark fell from 31 to 17. For the other three the notes end before the
last epoch.

The [running notes](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/train40_progress.md) of the
campaign left the branch on 23 July.

## Files

| Files | What they are |
|---|---|
| `*_e40*.yaml` | the long runs of the table, and the one for Qwen3.5-122B-A10B |
| `loss_*_e12*.yaml` | the other measures for the error; `_adam` are spare settings with Adam |
| `diagnostic_g31b_context_*`, `g31b_context_repair_*` | Gemma 4 31B with a repaired start: the blocks begin from the states of a model that has not read the passage. The runs were started on 20 July; how they ended is not recorded |
| `smoke_*_e3.yaml` | three epochs, to see that a large clean-up of the program had changed no number |

## How to repeat it

Each run needs four H100 cards with 80 GB and the teacher's recorded answers, which are not in the repository (see
[`h100_smoke`](../h100_smoke/README.md)). The files are laid over the base file of their model:

```bash
scripts/launch_v4_stages.sh configs/experiments/h100_smoke/base_qwen36_27b_v4_full.yaml \
    configs/experiments/train40/qwen36_27b_v4_ppp4_e40.yaml
```
