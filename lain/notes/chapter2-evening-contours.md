---
title: Finite-context GPT storage in Don Quijote
subtitle: Chapter II measured storage contours
date: 2 December 2026
geometry: margin=0.8in
fontsize: 10pt
---

## Progress through 17:00:03 Madrid time

The morning baseline was captured at 09:30:04 Madrid time. [Morning research note](chapter2-first-results.md)

| Sweep | Step cap | Peak LR | Registered | Results | Passes | New results | New passes |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main grid | 4,000 | 0.003 | 297 | 270 | 47 | 130 | 16 |
| Parallel sweep | 12,000 | 0.003 | 36 | 36 | 33 | 0 | 0 |
| Deep parallel sweep | 12,000 | 0.0015 | 9 | 9 | 7 | 2 | 1 |

A pass requires zero errors across the 3,697 targets, maximum token loss of at most 0.01 nats, and exact greedy replay from the beginning of the chapter through the end marker. The table counts trials with result records. The grid covers contexts 16, 32, and 64 through depth 128 using the same Chapter II corpus. The corpus fingerprint is `f5c55c818afe4336`.

## Width and depth at each context

Filled symbols mark passes under the indicated recipe. Crosses mark trials that reached their step cap. Open circles mark registered shapes without a result. The colored lines follow the lowest sampled passing width across adjacent depths in each recipe. The longer runs sample a smaller set of shapes. A single passing width gives an upper bound on the width needed at that depth.

### Context 16

![](chapter2-contour-context-16.png){width=98%}

### Context 32

![](chapter2-contour-context-32.png){width=98%}

### Context 64

![](chapter2-contour-context-64.png){width=98%}

## Remaining gaps in the 4,000-step grid

| Context | Depth | Widths without a result |
| --- | --- | --- |
| 16 | 1 | 256 |
| 16 | 2 | 256 |
| 16 | 4 | 256 |
| 16 | 8 | 256 |
| 16 | 16 | 256 |
| 16 | 32 | 256 |
| 16 | 64 | 256 |
| 16 | 96 | 256 |
| 16 | 128 | 256 |
| 32 | 1 | 256 |
| 32 | 2 | 256 |
| 32 | 4 | 256 |
| 32 | 8 | 256 |
| 32 | 16 | 256 |
| 32 | 32 | 256 |
| 32 | 64 | 256 |
| 32 | 96 | 256 |
| 32 | 128 | 256 |
| 64 | 1 | 256 |
| 64 | 2 | 256 |
| 64 | 4 | 256 |
| 64 | 8 | 256 |
| 64 | 16 | 256 |
| 64 | 32 | 256 |
| 64 | 64 | 256 |
| 64 | 96 | 256 |
| 64 | 128 | 256 |

The 12,000-step runs cover selected widths. In particular, the deep 12,000-step sweep uses width 64 at depths 64, 96, and 128. Depth 32 was sampled only in the 4,000-step grid.

## Smallest passing models

Each row gives the lowest parameter count observed to pass for that sweep and context. Perplexity is the exponential of mean token log loss.

| Sweep | Context | Width | Depth | Parameters | Step | Perplexity |
| --- | --- | --- | --- | --- | --- | --- |
| Main grid | 16 | 48 | 1 | 80,544 | 3,250 | 1.001865171 |
| Main grid | 32 | 48 | 1 | 81,312 | 2,500 | 1.002321740 |
| Main grid | 64 | 48 | 1 | 82,848 | 2,500 | 1.002480857 |
| Parallel sweep | 16 | 20 | 2 | 31,720 | 6,500 | 1.001777497 |
| Parallel sweep | 32 | 20 | 2 | 32,040 | 6,000 | 1.001902293 |
| Parallel sweep | 64 | 20 | 1 | 27,800 | 7,750 | 1.001551766 |
| Deep parallel sweep | 16 | 64 | 64 | 3,232,384 | 3,500 | 1.000757620 |
| Deep parallel sweep | 32 | 64 | 64 | 3,233,408 | 7,250 | 1.000596508 |
| Deep parallel sweep | 64 | 64 | 64 | 3,235,456 | 5,000 | 1.000802887 |

## Depth at width 64

Passing rows show the evaluation at the pass. The other rows use the evaluation with the fewest errors, with ties broken by maximum and then mean log loss. The two sweeps differ in both step cap and peak learning rate. A trial that reaches its cap without passing gives a lower bound on steps to the criterion under that recipe.

| Sweep | Context | Depth | Outcome | Step | Errors | PPL | Max NLL |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Main grid | 16 | 64 | Cap reached | 4,000 | 415 | 2.59787 | 5.44 |
| Main grid | 16 | 96 | Cap reached | 4,000 | 622 | 3.37967 | 6.37 |
| Main grid | 16 | 128 | Cap reached | 4,000 | 895 | 4.33753 | 6.45 |
| Main grid | 32 | 64 | Cap reached | 4,000 | 3056 | 52.0954 | 10.5 |
| Main grid | 32 | 96 | Cap reached | 4,000 | 2644 | 28.5745 | 9.55 |
| Main grid | 32 | 128 | Cap reached | 4,000 | 1070 | 5.24021 | 7.24 |
| Main grid | 64 | 64 | Cap reached | 4,000 | 2914 | 46.669 | 9.91 |
| Main grid | 64 | 96 | Cap reached | 4,000 | 3376 | 120.069 | 9.21 |
| Main grid | 64 | 128 | Cap reached | 4,000 | 2171 | 15.0879 | 8.19 |
| Deep parallel sweep | 16 | 64 | Pass | 3,500 | 0 | 1.00076 | 0.00569 |
| Deep parallel sweep | 16 | 96 | Pass | 9,500 | 0 | 1.00035 | 0.00939 |
| Deep parallel sweep | 16 | 128 | Cap reached | 10,500 | 1 | 1.00115 | 1.11 |
| Deep parallel sweep | 32 | 64 | Pass | 7,250 | 0 | 1.0006 | 0.00791 |
| Deep parallel sweep | 32 | 96 | Pass | 7,750 | 0 | 1.00039 | 0.0092 |
| Deep parallel sweep | 32 | 128 | Cap reached | 12,000 | 0 | 1.00093 | 0.0572 |
| Deep parallel sweep | 64 | 64 | Pass | 5,000 | 0 | 1.0008 | 0.00896 |
| Deep parallel sweep | 64 | 96 | Pass | 9,500 | 0 | 1.00026 | 0.00927 |
| Deep parallel sweep | 64 | 128 | Pass | 7,500 | 0 | 1.00059 | 0.00936 |

These runs retain per-step metrics and outcome records. Both sweeps verify greedy replay in memory and have checkpoint writes disabled.
