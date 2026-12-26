# A model small enough to try everything in minutes

Does a model learn a fact if each of its blocks learns alone, and what exactly has to be in the lesson? On a large model one answer takes
hours. This one has 4 blocks and 675,712 parameters and runs on any processor. Its language has 74 symbols and a single kind of sentence,
the fact: three symbols that ask and six that answer. It can read a fact from a passage with four of them, and it knows 256 facts by heart.

The model was trained from scratch in the ordinary way, as every language model is (`base4`). The experiment begins after that: 48 new
facts, which the model can answer only with the passage, are to be written into it block by block.

## What came out

From Table 2 of [paper 3](../../paper3_recite_then_read.md) (24 December 2026), facts recited out of 48 without the passage:

| The lesson | Recited |
|---|---|
| none | 0 (48 with the passage) |
| all tokens of the prompt count, and the passage is cut out: `deployed.yaml` | 45 |
| only the answer counts: `ablate_loss.yaml` | 1 |
| all tokens count, but the empty places of the passage remain: `ablate_view.yaml` | 5 |

So a block has to learn exactly the sequence that it will see later, and all of it. Success comes late: the first facts appear when 12 to
14% of the error is left, and nine out of ten at 5 to 7% (Section 3.2). It does not matter whether the errors of all tokens are measured by
one common size or each by its own, `nmse` or `row_nmse`: 43 to 46 facts (Section 3.4).

## Files

| File | What it does |
|---|---|
| `base4/` | the model, ready to use |
| `common.py`, `pretrain.py` | the language and the shape of the model; training from scratch, 25 minutes on one core |
| `make_items.py`, `examples.jsonl` | the 48 new facts. The symbols are written as Chinese characters without any meaning |
| `run.py` | runs a program of the repository, such as `scripts/train.py`, unchanged on this model and without a graphics card |
| `score_recitation.py` | counts the recited facts |
| `curves.py` | asks the model every few passes, and shows how recall depends on the error that is left |

## How to repeat it

The commands are in the [guide one folder up](../README.md#small_models). They need no graphics card. The checkout has to be a git
repository with a commit, because the trainer writes the commit into its log. Another processor may give one or two facts more or less.

A model of 8 blocks made in the same way is in [`base8`](../../paper4_programs/base8/README.md), for paper 4.
