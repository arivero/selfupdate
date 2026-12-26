# GPT storage capacity

Lain measures how much context, hidden width, and depth a GPT needs to store one document. The first corpus is chapter II of Part I of *Don Quijote de la Mancha*. Each GPT starts from random weights and learns the chapter's next-token targets. The sweep uses Selfupdate's PyTorch stack and runs independently from its layerwise distillation pipeline.

The dated reports, up to the final one of 4 December 2026, are in the [notes](notes/README.md).

## Chapter II

The corpus includes the heading, joins wrapped lines within prose paragraphs, and preserves paragraph and verse line breaks. It comes from Project Gutenberg's edition and uses a pinned transcription. [Project Gutenberg](https://www.gutenberg.org/ebooks/2000), [GITenberg transcription](https://github.com/GITenberg/Don-Quijote_2000/blob/7879f2c1653ec515d125f49b177c3ef7f596bc3f/2000-8.txt)

The pinned Qwen3-0.6B tokenizer produces 3,696 chapter tokens and 1,078 distinct token IDs. Preparation checks that these IDs decode to the exact normalized chapter. A fixed bijection maps the observed token IDs into a compact vocabulary. Two added symbols mark the start and end of the document. The vocabulary and its mapping are fixed across runs, and the reported parameter count includes the tied embedding and output matrix. [Tokenizer revision](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca)

**Nine tokens is the exact minimum context for chapter II under this protocol.** At eight tokens there are three ambiguous suffixes, forcing at least three errors among the 3,697 targets, including the end marker. The empirical minimum mean negative log-likelihood is 0.001124935 nats at context eight, equivalent to perplexity 1.001125568. At nine, every suffix has a single observed successor.

For each target position, the input consists of the previous `C` tokens, truncated at the start marker. An identical input gets an identical distribution. Within each suffix group, the modal successor minimizes token errors and the empirical successor distribution minimizes log loss. The preparation step sums these optima across the chapter. The generated `chapter2.json` contains the exact error and entropy bounds for all `C` through the minimum, plus a pair of conflicting target positions wherever one exists.

## Storage criterion

Zero cross-entropy corresponds to perplexity **1**. A finite-logit softmax approaches that limit. The sweep records a shape as successful when the model gets every token right, including the end marker, the maximum token negative log-likelihood is at most 0.01 nats, and greedy decoding starting with only the start marker reproduces the entire chapter. The default threshold requires at least `exp(-0.01)` probability for every target. `--epsilon` sets a stricter threshold. The report retains mean and maximum negative log-likelihood, the minimum logit margin, and perplexity minus one.

Each example uses a fresh causal window with learned positions restarted at zero. The model receives no chapter offset or carried state. Early prefixes are padded on the right, beyond the supervised position. The architecture uses pre-normalized causal attention, a 4× GELU multilayer perceptron, and depth-scaled residual initialization. `width` controls the residual stream, and `layers` counts Transformer blocks. Training uses AdamW with warmup and cosine decay, and evaluation uses full-precision weights and float64 log-loss accumulation.

All metrics are measured on the entire training document. A successful shape establishes an attainable point for this architecture and recipe. A budget-exhausted shape remains unresolved as a capacity question. The report shows sampled context slices and the successful shapes that are undominated in context, width, and depth. Its frontier can move as new widths, seeds, or recipes are tested.

## First measured slice

Seed 17 used a 4,000-step budget with batch size 128 on an RTX 3060. At context nine, a width-48, one-layer GPT with 80,208 trainable parameters reproduced all 3,697 targets by greedy decoding at step 3,000. Its perplexity was 1.001899 and its maximum token loss was 0.009320 nats. Width 32 with one layer reached zero teacher-forced errors, with a maximum token loss of 0.073761 nats at step 4,000.

Under that same budget, width 48 was the smallest sampled width to pass at contexts 9, 18, 36, and 72, both with one layer and with two. Width 32 reached zero teacher-forced errors in all eight of those trials. The worst token loss across a chapter remained above 0.01 nats in each width-32 trial.

The context-eight control (width 128, two layers) reached the theoretical minimum of three errors. Its measured perplexity was 1.001413, lower than that of the successful width-48 model. Full greedy replay and maximum token loss expose the ambiguities that an average can hide.

With a 10,000-step budget, width 24 and two layers reached the same storage criterion at step 5,250. This model has 40,200 parameters, perplexity 1.001771, and maximum token loss 0.009296 nats. Its saved weights independently replayed the full chapter on CPU. With the same budget, width 24 and one layer still made four errors.

A separate width-96, one-layer trial with a stricter 0.0001-nat limit had zero teacher-forced errors, perplexity 1.0000447, and maximum token loss 0.0002064 nats at step 10,000. It ended above the stricter limit.

## Width-two probe

At width two and one layer, the 4,000-step GPU runs missed at least 3,457 of 3,697 targets across contexts 9, 18, 36, and 72. The full-precision CPU run at context nine missed at least 3,460. The planned 256-token vocabulary change is conditional on successful recall at this shape, so the active sweep uses the Qwen3 vocabulary.

A fixed 256-entry UTF-8 byte vocabulary can reserve `0xFE` and `0xFF` for the two document markers. The same chapter would have 12,760 byte tokens and an exact minimum context of 30 bytes. Brute-force suffix counts give one unavoidable error at context 29 and zero at 30.

## Longer-budget results

At context nine, width 20 and two layers passed at step 10,500 of a 30,000-step run. It used 31,580 parameters, reached perplexity 1.000737691, and had maximum token loss 0.008991 nats. Width 24 and one layer reached lower perplexity, 1.000438754, but still missed one token at step 30,000. The overnight queue tests the one-layer shape at longer budgets and a second seed. It also includes a confidence run targeting maximum token loss of 0.00001 nats. The reports record `perplexity_minus_one` directly.

Extending the width-two, one-layer CPU run to 30,000 steps still left 3,457 errors at its best checkpoint, so the active corpus continues to use Qwen3.

At a 60,000-step budget, width 24 and one layer at context nine passed at step 47,750. It used 33,192 parameters, with perplexity 1.000066404 and maximum token loss 0.008477 nats. A separate width-96, one-layer run passed the 0.0001-nat limit at step 11,250, with perplexity 1.000021626.

## Run from the Selfupdate root

Use the Selfupdate Python environment with `torch>=2.10` and `tokenizers` (included with Transformers). Plotting uses `matplotlib`.

```bash
python -m lain.corpus
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m lain.sweep --contexts 9 --widths 48 --layers 1 --eval-every 250 --save-weights
python -m lain.sweep --contexts 9 --widths 24 --layers 2 --steps 10000 --eval-every 250 --save-weights
python -m lain.report --plot
```

The full grid profile crosses contexts **16, 32, and 64** with 11 widths from 12 to 256 and nine depths from 1 to 128. That gives 297 trials per seed. The grid starts at width 64 and depth 128, cycling through all three contexts at each depth. The nine-token minimum is a reference run available with `--contexts 9`. Use `--widths`, `--layers`, `--contexts`, and `--seeds` to refine the grid. A measured run below the context bound requires `--train-ambiguous`. By default, the sweep records such a shape as impossible without training it.

```bash
python -m lain.sweep --profile grid --eval-every 250 --save-weights \
  --output lain/runs/chapter2-shape --plan-only
nohup setsid python -u -m lain.sweep --profile grid --eval-every 250 --save-weights \
  --output lain/runs/chapter2-shape \
  > lain/runs/pipeline_grid.log 2>&1 < /dev/null &
python -m lain.report lain/runs/chapter2-shape --output lain/runs/chapter2-shape-frontier --plot
```

The sweep records every selected configuration at launch and skips completed configurations on restart with the same recipe. Interrupted trials restart from their seed. `--save-weights` saves weights for successful trials. Run artifacts are under `lain/runs/`. Per-run metadata records the corpus hash, Torch version, precision, hardware, seed, and recipe. Pass one or more sweep directories to `lain.report` to produce coverage, frontier plots, and CSV tables grouped by corpus and training recipe. The plots include points awaiting results, even at depths where training has yet to complete.
