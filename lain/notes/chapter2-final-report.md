---
title: Finite-context GPT storage in Don Quijote
subtitle: Final Chapter II report
geometry: margin=0.85in
fontsize: 10pt
---

## Findings

The smallest model that reproduced the entire chapter has **16,100 parameters** at **context 32, width 10, and 4 layers**. It passed at step **113,000** under a **120,000-step** schedule, with perplexity **1.001131333** and maximum token log loss **0.0098794 nats**. Seed 17 passed at this shape. Seed 41 reached zero token errors but stopped above the loss cap at 0.01616 nats. The smallest shape verified on both seeds had 16,728 parameters at context 16, width 12, and two layers. The previous day's smallest pass had 20,090 parameters.

The observed frontier is nearly constant in parameter count for some shallow configurations. It rises at the deepest measured passing points. The report tests a matched sequence of widths near 20,000 parameters, records time-to-pass separately for each schedule, and compares actual parameter counts with gzip's file size. The snapshot was taken on 04 December 2026 at 10:00:10 Madrid time.

## Corpus and exact context bound

The corpus is the verse-preserving text of Chapter II of Part I, including its heading and paragraph breaks. It has 3,696 Qwen3 text tokens, with 1,078 distinct IDs. The compact embedding vocabulary has 1,080 entries, including the beginning and end markers. Training and evaluation cover all 3,697 targets, including EOS. The training configuration fingerprint is `f5c55c818afe4336`. [Pinned edition](https://github.com/GITenberg/Don-Quijote_2000/blob/7879f2c1653ec515d125f49b177c3ef7f596bc3f/2000-8.txt) · [Pinned tokenizer](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

Group target positions by their preceding suffix of at most $C$ tokens. With target count $n_{g,t}$ in group $g$, the exact minimum error count over deterministic suffix predictors is $\sum_g (n_g-\max_t n_{g,t})$. Three suffix groups are ambiguous at context eight, yielding three unavoidable errors. At context nine every group has a unique successor. The measured eight-token control reached the three-error floor. A longer available context can still affect optimization and the width needed in this model family. [Method and prefix intervention](chapter2-first-results.md)

## Models and passing criterion

Each scratch GPT uses pre-normalization, causal attention, a four-times-width GELU MLP, learned positions reset per window, depth-scaled residual initialization, and tied input and output embeddings. The sweep samples all targets in shuffled order with batch size 128. It uses AdamW with warm-up and cosine decay, with separate step-cap and peak-rate recipes. The step cap also determines the decay schedule. A pass requires zero token errors on the full corpus, maximum token NLL at most 0.01 nats, and exact greedy replay from BOS through EOS.

With context $C$, hidden width $W$, and layer count $L$, the counted trainable parameters are

$$P=(1080+C+2)W + L(12W^2+4W).$$

The first term includes the tied embeddings, window positions, and final normalization. The block term gives the depth cost. Where it dominates, a constant-parameter profile calls for width proportional to $L^{-1/2}$.

## Smallest observed passes

| Context | Width | Depth | Parameters | Best step | Step cap | Seed | Perplexity |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 9 | 14 | 2 | 20,090 | 35,750 | 60,000 | 17 | 1.000623437 |
| 16 | 12 | 2 | 16,728 | 83,250 | 120,000 | 17 | 1.001154401 |
| 32 | 10 | 4 | 16,100 | 113,000 | 120,000 | 17 | 1.001131333 |
| 64 | 10 | 4 | 16,420 | 104,750 | 120,000 | 41 | 1.001173843 |

These are measured working shapes across the tested recipes. Time-to-pass and seed identity appear beside the parameter count because narrow configurations can reach the limit of their training schedule.

## Is the parameter count approximately constant?

At context nine, the earlier 60,000-step trials passed with 20,090 parameters at two layers and width 14, and with 20,196 parameters at four layers and width 12. The field below compares shapes near this scale using the later common recipe. A non-passing measurement shows the error count and the maximum token NLL at its best reported evaluation. An em dash marks a missing outcome for the indicated recipe and seed.

| Layers | Width | Parameters | 60k, seed 17 | 120k, seed 17 | 120k, seed 41 |
| --- | --- | --- | --- | --- | --- |
| 1 | 16 | 20,592 | 3 errors / 0.738 nats | — | — |
| 2 | 14 | 20,090 | Pass at 35,750 | — | — |
| 4 | 12 | 20,196 | Pass at 37,250 | — | — |
| 8 | 10 | 20,830 | 0 errors / 0.0184 nats | Pass at 109,250 | — |
| 16 | 8 | 21,528 | — | — | — |
| 32 | 6 | 21,138 | — | — | — |

The deep refinement supplies a second comparison. At context 32, the sampled passing width of 12 persists from 8 to 128 layers. Because width stays fixed, the parameter count grows from 27,576 to 240,696. The separate peak rates and observed passing steps are shown explicitly. These measured points support a shallow near-constant band and a rising deep frontier over the sampled settings.

| Layers | Parameters | Peak LR | Passing step |
| --- | --- | --- | --- |
| 8 | 27,576 | 0.003 | 16,250 |
| 16 | 41,784 | 0.003 | 15,000 |
| 32 | 70,200 | 0.003 | 14,000 |
| 64 | 127,032 | 0.0015 | 15,250 |
| 96 | 183,864 | 0.0015 | 14,750 |
| 128 | 240,696 | 0.0015 | 16,750 |

## A 16,000-parameter starting band at context 16

At each depth the first anchor is the narrowest admissible integer width with at least 16,000 parameters. Deeper layers make this band coarse because changing width by one can move thousands of parameters. The 60,000-step anchor trials use peak rate 0.003 through depth 32 and 0.0015 at depths 64 and above. The next narrower point appears beside it when measured.

| Depth | Width | Parameters | Peak LR | Anchor outcome | One-width-below outcome |
| --- | --- | --- | --- | --- | --- |
| 1 | 13 | 16,354 | 0.003 | 52 errors / 4.15 nats | — |
| 2 | 12 | 16,728 | 0.003 | Pass at 59,500 | — |
| 4 | 11 | 18,062 | 0.003 | Pass at 53,000 | — |
| 8 | 9 | 17,946 | 0.003 | 0 errors / 0.172 nats | — |
| 16 | 7 | 17,542 | 0.003 | 295 errors / 11.2 nats | — |
| 32 | 6 | 21,180 | 0.003 | 681 errors / 19.3 nats | — |
| 64 | 4 | 17,704 | 0.0015 | 2,764 errors / 17 nats | — |
| 96 | 4 | 24,360 | 0.0015 | 2,969 errors / 16.9 nats | — |
| 128 | 3 | 18,654 | 0.0015 | 3,260 errors / 12.8 nats | — |

The planned width-2, 96-layer diagnostic has 7,572 parameters. It had no recorded outcome by the cutoff.

## Why test contexts longer than nine?

A wide window lets the model initially use a chapter-specific earlier prefix. The independent context-64 probe tests whether the trained model later works with the recent suffix alone, or with an older prefix it did not see during training. It uses width 12 and two layers, keeps training through a 240,000-step schedule, and checks every 2,500 steps. The suffix test keeps the last nine tokens at their original position indices and blocks access to the earlier tokens. The swap test keeps that same suffix and replaces the older prefix. It excludes any resulting full window that occurs in training. Exact replay of the full text is verified separately.

The first exact full-context replay was at step 165,000.

| Step | Full errors | Full max NLL | Suffix-9 errors | Swapped-prefix errors |
| --- | --- | --- | --- | --- |
| 2,500 | 1354 | 14.1 | 3064 | 2718 |
| 162,500 | 0 | 0.0168 | 3359 | 3136 |
| 165,000 | 0 | 0.00715 | 3373 | 3129 |
| 170,000 | 114 | 18.2 | 3358 | 3109 |
| 240,000 | 0 | 0.00067 | 3379 | 3171 |

Held-out prefix errors stayed high after exact replay. At the final evaluation, the suffix-nine intervention gave 3,379 errors and the swapped-prefix intervention gave 3,171 errors, both over 3,634 positions. Neither intervention showed a sustained late improvement in this run. [Full trajectory](chapter2-final-prefix-metrics.csv) · [Probe script](chapter2-prefix-probe.py)

## Measured width–depth frontiers

Each plot gives one context. A filled point passed under at least one tested recipe. The dashed line traces the smallest sampled passes at adjacent layer counts. Open points mark registered shapes still awaiting an outcome. The plots pool measured recipes for geometry, and the tables retain the step caps and rates. A shape that exhausts its cap constrains the sampled recipe and seed.

### Context 9

![](chapter2-final-context-9.png){width=98%}

### Context 16

![](chapter2-final-context-16.png){width=98%}

### Context 32

![](chapter2-final-context-32.png){width=98%}

### Context 64

![](chapter2-final-context-64.png){width=98%}

## Trial coverage

There are 566 outcome records, 212 verified passes, and 0 registered recipe-and-seed configurations with no outcome at the snapshot. The table counts recorded trials. The four figures group these outcomes by geometry. [Full outcome table](chapter2-final-results.csv)

| Step cap | Peak LR | Outcomes | Passes | Cap reached | Run errors |
| --- | --- | --- | --- | --- | --- |
| 4,000 | 0.003 | 366 | 80 | 285 | 0 |
| 10,000 | 0.003 | 3 | 1 | 2 | 0 |
| 12,000 | 0.0015 | 19 | 13 | 6 | 0 |
| 12,000 | 0.003 | 62 | 49 | 13 | 0 |
| 24,000 | 0.0015 | 28 | 19 | 9 | 0 |
| 24,000 | 0.003 | 21 | 14 | 7 | 0 |
| 30,000 | 0.003 | 14 | 9 | 5 | 0 |
| 60,000 | 0.0015 | 3 | 0 | 3 | 0 |
| 60,000 | 0.003 | 26 | 12 | 14 | 0 |
| 120,000 | 0.003 | 24 | 15 | 9 | 0 |

## Size relative to the original text and gzip

The exact UTF-8 training text occupies **12,760 bytes**. GNU `gzip -n -6` produces **5,485 bytes (43,880 bits)** for this same byte sequence. Decompression was checked against the original bytes.

| Reference unit | Parameters per unit in the smallest verified model |
| --- | ---: |
| gzip bit | 0.3669 |
| gzip byte | 2.9353 |
| UTF-8 byte | 1.2618 |

The reciprocal of the first row is **2.725 gzip bits per parameter**. The weight array would occupy 64,400 bytes at dense FP32 and 4,025 bytes at a packed two bits per weight. The tied token embedding alone has 10,800 parameters. The replay check used the unquantized weights. A lossless neural archive would also need a verified weight encoding and decoder, including any chapter-specific token-ID mapping and quantization metadata. [Language Modeling Is Compression](https://arxiv.org/abs/2309.10668)

The controlled studies of Allen-Zhu and Li and Morris et al. report roughly two and 3.6 bits of synthetic information per parameter, respectively. Their estimands use the information in specified data distributions. Here the numerator is the size of one real compressor's representation of one historical chapter. Basareh et al. also find that small widths can require longer training to achieve perfect memorization on synthetic facts. This study measures the interacting effects of context, width, depth and training schedule on a fixed text. [Knowledge Capacity Scaling Laws](https://arxiv.org/abs/2404.05405) · [How Much Can Language Models Memorize?](https://proceedings.mlr.press/v306/morris26a.html) · [How Much Information Can We Fit Inside a Transformer?](https://arxiv.org/abs/2610.34553)

## Reproduction

Run `python -m lain.corpus` from the repository root to obtain the pinned text, tokenizer mapping and exact context bound. Use `python -m lain.sweep` with the context, width, layers, steps, peak learning rate and seed in the outcome table. The measured runs use batch size 128 and evaluations every 250 steps. Each pass records its measured loss, error count and greedy replay outcome. The final overnight wave wrote metrics and outcomes with checkpoint writes disabled. [Morning note](chapter2-first-results.md) · [Noon report](chapter2-noon-progress.md) · [Earlier contours](chapter2-evening-contours.md)
