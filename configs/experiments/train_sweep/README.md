# Which optimizer, which learning rate? (20 July 2026)

Five short runs were to choose the settings for the long ones in [`train40`](../train40/README.md). Gemma 4 26B-A4B learned the 2,071
questions about Machado and *Don Quijote* for 12 epochs, block by block, each block on the states of the teacher (the same model with the
passage in its prompt). Everything but the optimizer and its rate is equal.

## What came out

| File | Optimizer and learning rate | Error at the output, change in 12 epochs | Words recalled without the passage |
|---|---|---|---|
| `..._sgd_lr1e6` | plain gradient descent, 1e-6 | 0.13% less | unchanged |
| `..._sgd_lr3e6` | the same, 3e-6 | 0.74% less | unchanged |
| `..._adam_lr3e7` | Adam, 3e-7 | about as much | a tenth less |
| `..._adam_lr1e6` | Adam, 1e-6 | 2.49% less | a tenth less |
| `..._adamlowmom_lr1e6` | Adam that forgets faster (first beta 0.5), 1e-6 | as with the usual Adam | a tenth less |

The error is the cross-entropy of the teacher's answers when the last block reads the teacher's states. None of these runs taught the model
anything it could say. Plain gradient descent at 3e-6 was chosen, because it moved a little and seemed to cost no recall. Over 40 epochs it
did cost some. Each recall score rests on 8 questions per task, so single numbers mean little.

The [notes of that day](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/train40_handoff.md) have
the details. They left the branch on 23 July.

## How to repeat it

One run needs four H100 cards and the teacher's recorded answers, which are not in the repository (see
[`h100_smoke`](../h100_smoke/README.md)). All five files are laid over the base file of the model:

```bash
scripts/launch_v4_stages.sh configs/experiments/h100_smoke/base_gemma4_26b_v4_full.yaml \
    configs/experiments/train_sweep/train_sweep_26b_sgd_lr3e6.yaml
```
