---
title: Finite-context GPT storage in Don Quijote
subtitle: Chapter II results and suffix interventions
date: 2 December 2026
geometry: margin=0.9in
fontsize: 11pt
---

## Findings

A window of **nine Qwen3 tokens** is necessary and sufficient for an unambiguous successor at every position of the prepared Chapter II. At context nine, the smallest successful model in the reference runs used **width 16, 2 layers, and 23,728 parameters**. The first-pass grid measures three longer context lengths and extends to **128 Transformer layers**. At the snapshot time, **140 of 297 trials had completed, with 31 passing**. Removing distant context from finished long-window models sharply degraded recall, even with the sufficient nine-token suffix intact.

## Corpus and exact context bound

The document is Part I, chapter II of *Don Quijote de la Mancha*, including the heading. The extraction joins wrapped prose and preserves verse line breaks. The pinned Qwen3-0.6B tokenizer produces 3,696 text tokens from 1,078 distinct IDs. A fixed bijection compacts those IDs. A start marker and an end marker yield 3,697 next-token targets, including the end marker. The reported parameter counts include the tied embedding and output matrix. [Project Gutenberg edition](https://www.gutenberg.org/ebooks/2000), [pinned transcription](https://github.com/GITenberg/Don-Quijote_2000/blob/7879f2c1653ec515d125f49b177c3ef7f596bc3f/2000-8.txt), [tokenizer revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

For context length $C$, group the target positions by their preceding suffix $s$ of at most $C$ tokens. Identical suffixes receive identical predictions in a deterministic window-local model. Write $n_{s,y}$ for the count with successor $y$, $n_s$ for the group size, and $n$ for the total targets. The exact minimum number of errors and empirical mean log-loss lower bound over all suffix predictors are

$$
E_C = \sum_s (n_s - \max_y n_{s,y}), \qquad
H_C = \frac{1}{n}\sum_{s,y:n_{s,y}>0} n_{s,y}\log\frac{n_s}{n_{s,y}}.
$$

The modal successor minimizes errors. The empirical successor probabilities minimize log loss within each group. At context eight, three ambiguous suffixes force three errors and a mean log loss of at least 0.001124935 nats, or perplexity 1.001125568. At context nine, all groups have a single successor. The context-eight training control reached the three-error floor at perplexity 1.001413.

## Model and storage criterion

Each GPT starts from random weights and uses pre-normalized causal attention, a four-times-width GELU multilayer perceptron, and depth-scaled residual initialization. Learned positions start at zero in each input window. The loss is on the one successor at the end of each window. Early prefixes are padded on the right, past the scored position. A seeded permutation shuffles all 3,697 target positions each epoch, in 28 full batches of 128 and a final batch of 113. Optimization uses AdamW with warmup and cosine decay.

Zero mean negative log-likelihood corresponds to perplexity 1. A finite-softmax model can approach that limit. The principal storage criterion requires zero full-document token errors, maximum token loss at most 0.01 nats, and exact greedy replay from the start marker through the end marker. Tracking the worst token is important because mean perplexity can be close to one even with an incorrect successor. The stronger confidence run used a separate 0.0001-nat cap.

## Reference runs at the nine-token bound

The rows below are successful and use the smallest saved model for each indicated reference. The step cap determines the learning-rate schedule, so different caps are reported as different training recipes.

| Reference | Width | Depth | Parameters | Step / cap | Perplexity | Max loss |
| --- | --- | --- | --- | --- | --- | --- |
| Smallest | 16 | 2 | 23,728 | 13,250 / 30,000 | 1.001045490 | 0.00941 |
| One layer | 24 | 1 | 33,192 | 47,750 / 60,000 | 1.000066404 | 0.00848 |
| High confidence | 96 | 1 | 215,712 | 11,250 / 30,000 | 1.000021626 | 9.81e-05 |

## Context and depth sweep

The snapshot was taken at **09:30 Madrid time**. The planned first pass crosses contexts 16, 32, and 64 with widths 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, and 256 and depths 1, 2, 4, 8, 16, 32, 64, 96, and 128. It uses seed 17 and a 4,000-step cap per shape. Across the plan, 31 trials passed, 109 exhausted the cap, 0 had run errors, and 157 awaited results. The narrowest passing width in each row is scoped to the completed trials under this recipe. A budget-exhausted model leaves its eventual capacity open.

| Context | Depth | Results | Passes | Minimum passing width |
| --- | --- | --- | --- | --- |
| 16 | 1 | 5 | 3 | 48 |
| 16 | 2 | 5 | 3 | 48 |
| 16 | 4 | 5 | 2 | 64 |
| 16 | 8 | 5 | 3 | 48 |
| 16 | 16 | 5 | 0 | — |
| 16 | 32 | 5 | 0 | — |
| 16 | 64 | 5 | 0 | — |
| 16 | 96 | 6 | 0 | — |
| 16 | 128 | 6 | 0 | — |
| 32 | 1 | 5 | 3 | 48 |
| 32 | 2 | 5 | 3 | 48 |
| 32 | 4 | 5 | 3 | 48 |
| 32 | 8 | 5 | 0 | — |
| 32 | 16 | 5 | 1 | 96 |
| 32 | 32 | 5 | 0 | — |
| 32 | 64 | 5 | 0 | — |
| 32 | 96 | 6 | 0 | — |
| 32 | 128 | 6 | 0 | — |
| 64 | 1 | 5 | 3 | 48 |
| 64 | 2 | 5 | 3 | 48 |
| 64 | 4 | 5 | 3 | 48 |
| 64 | 8 | 5 | 1 | 48 |
| 64 | 16 | 5 | 0 | — |
| 64 | 32 | 5 | 0 | — |
| 64 | 64 | 5 | 0 | — |
| 64 | 96 | 5 | 0 | — |
| 64 | 128 | 6 | 0 | — |

The width-64 high-depth anchors make the effect of context visible at a fixed width, depth, and step cap. Each row gives the checkpoint selected by fewest errors, then maximum and mean log loss.

| Context | Depth | Checkpoint | Errors | Perplexity |
| --- | --- | --- | --- | --- |
| 16 | 96 | 4000 | 622 | 3.37967 |
| 16 | 128 | 4000 | 895 | 4.33753 |
| 32 | 96 | 4000 | 2644 | 28.5745 |
| 32 | 128 | 4000 | 1070 | 5.24021 |
| 64 | 96 | 4000 | 3376 | 120.069 |
| 64 | 128 | 4000 | 2171 | 15.0879 |

## Longer runs at the same context values

The parallel 12,000-step sweep had 43 completed trials, with 39 passing.

| Context | Width | Depth | Parameters | Step | Perplexity |
| --- | --- | --- | --- | --- | --- |
| 16 | 20 | 2 | 31,720 | 6,500 | 1.001777497 |
| 32 | 20 | 2 | 32,040 | 6,000 | 1.001902293 |
| 64 | 20 | 1 | 27,800 | 7,750 | 1.001551766 |

The table gives the smallest passing model by parameter count at each measured context in this sweep. The first-pass grid and the longer runs use different step caps and learning-rate schedules. The deep probes in the longer sweep also halve the peak learning rate.

## Do long-window models learn to ignore the prefix?

We removed the older tokens from the retained positions' computation at every layer and kept the positions of the nine-token suffix unchanged. Each row scores the same 3,626 targets with a full preceding history at all tested context sizes. The three models use width 48, one layer, seed 17, and the 4,000-step cap. Their saved checkpoints had passed full-context recall.

| Training context | Full errors | Full PPL | Last-nine errors | Last-nine PPL |
| --- | --- | --- | --- | --- |
| 18 | 0 | 1.002134 | 1070 | 6.329 |
| 36 | 0 | 1.002375 | 2323 | 100.374 |
| 72 | 0 | 1.002007 | 2882 | 680.403 |

The nine-token suffix is sufficient in the corpus. These fitted solutions depend strongly on older tokens at their first successful checkpoint. Even withholding just the oldest eight tokens of the context-72 model introduces 107 errors. A test of late invariance would keep training under the same long context and track the penalty from removing or replacing the older prefix. A declining penalty after exact full-context recall would support a cleanup mechanism for this task. Grokking in the original algorithmic studies concerns delayed generalization to held-out inputs. Here the prefix intervention changes the available evidence for targets seen during training. [Power et al.](https://arxiv.org/abs/2201.02177), [Nanda et al.](https://arxiv.org/abs/2301.05217)

## Depth and training budget

Chinchilla estimates how to trade parameter count against tokens under a compute budget for language-model training. Its scaling runs use less than one epoch of data. Repeated passes over one chapter address a different question about optimization and storage on a fixed document. Here the most informative quantity is how many steps and FLOPs each shape needs to meet the same recall and confidence criterion. Width, depth, and context can each affect that quantity. An equal-parameter comparison across widths and depths would test the depth hypothesis more directly. Runs that reach the step cap before passing contribute a lower bound on steps to the criterion under that recipe. [Hoffmann et al.](https://arxiv.org/abs/2203.15556)

## Reproducing the measurements

Run from the Selfupdate repository root using its PyTorch environment.

```bash
python -m lain.corpus
python -m lain.sweep --profile grid --eval-every 250 \
  --output lain/runs/chapter2-shape
python -m lain.report lain/runs/chapter2-shape --plot
```

The prefix intervention was evaluated before the saved weights were deleted. A future training run can evaluate the same intervention in memory with `window_dataset` in `lain.gpt`. Use the same target positions from the 72-token window onward. For a suffix of length $k$ from a trained context $C$, embed only its last $k$ tokens with position indices $C-k$ through $C-1$. Apply the trained blocks, final normalization, and tied readout at the last position. Repeat with $k=C$ to verify the full-context control. The corpus configuration fingerprint is `f5c55c818afe4336`.
