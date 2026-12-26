# Eight blocks instead of four: does a deeper model hold more?

This is the bigger twin of [`base4`](../../paper3_programs/small_models/README.md), a tiny language model for experiments: 8 blocks of the
same width instead of 4, and 1,332,352 parameters. Its language has 74 symbols and one kind of sentence, the fact. It was trained from
scratch in the same way and as long. The two together show what depth alone does for a memory whose blocks learn one by one.

## What came out

New facts recited without the passage ([paper 4](../../paper4_how_much_fits.md), 25 December 2026, Sections 3.2 to 3.4):

| How the facts were written in | 4 blocks | 8 blocks |
|---|---|---|
| an equation for each block; so many facts that half of them are recited | about 57 | about 162 |
| training, each block reads what the blocks below it really produce; of 384 facts | 334 | 384 |
| training, each block reads the teacher's perfect states; of 384 facts | 120 | 155 |

Depth helps, and much more if a block learns on the errors that it will meet. With 768 facts the 8 blocks still recited 767. Section 9.3
uses the same two models to ask whether the blocks can be trained apart from each other. Each number is one run, except for the equation
(three draws of facts).

## Files and use

The folder holds the weights in two parts, the settings and the tokenizer, in the usual form of the Transformers library. The programs one
folder up load it: `depth_small.py` (the equation), `train_small.py` and `train_modes.py` (training). From `paper/paper4_programs`, without
a graphics card:

```bash
python train_small.py 8 384 own 2000      # blocks, facts, what a block reads (own or teacher), steps; about a quarter of an hour
```

The results land in `work`, or in the folder that `PAPER4_WORK` names; those of the paper are `depth_small.jsonl`, `train_small.jsonl` and
`train_modes.jsonl` in [`paper4_data`](../../paper4_data/README.md). `python ../paper3_programs/small_models/pretrain.py 8 5000 base8` made
the model, in under an hour.
