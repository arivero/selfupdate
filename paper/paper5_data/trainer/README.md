# Can the trainer of this repository teach a text after all? (25 December 2026)

The trainer in [`scripts`](../../../scripts/README.md), version 4.6, teaches every block of a model alone. In July none of its large models
learned to recite ([`runs`](../../../runs/README.md)). In December a possible reason was found: only the words of the answer had counted in
the lesson, although the model in use also has to work through the question before them. This is the test of the repaired trainer, on one
RTX 3060: Qwen3-0.6B, five questions about Machado's *La tierra de Alvargonzález* and *Don Quijote*, and adapters of rank 256.

## What came out

It can, for three of the five answers ([paper 5](../../paper5_room_after_all.md), Section 7):

| | Error left in the blocks | Answers word for word | Tokens right | Benchmark |
|---|---|---|---|---|
| Untrained | 100% | 0 of 5 | 49.6% | 45.7 |
| **The lesson, 2,400 passes** | 0.6% | **3 of 5** | 99.2% | 36.0 |
| The same, but only the answer counts | 0.7% | 0 of 5 | 91.9% | 38.3 |
| The same, but the empty places of the passage stay in the lesson | 0.5% | 1 of 5 | | 38.0 |
| An equation for each block instead of training | | 2 of 5 | | 39.0 |

- Both repairs are needed: all tokens have to count, and the passage has to be cut out of the lesson, because the model in use does not have
  it.
- The model pays with other abilities: the benchmark (three sets of school and everyday questions) falls by 9.7 points. Nothing in this
  lesson protected them; paper 5 shows in Section 5 how to do that.
- With five questions one answer more or less is 20 points. During the last 1,000 passes the count changed between 2 and 3.
- As a last step the model learned to recite 16 passages from Wikipedia with an equation for each block: 14 came out word for word, and 33
  of 38 new questions were answered after reciting.
- The written task also asked for a comparison trained through the whole model. It was made, and nothing is reported from it.

## Files

| File | What it is |
|---|---|
| `main.yaml` | the settings of the main run |
| `curves.txt` | three trials of 200 passes with different learning rates, then the main run, every 50 passes: `share left` is the error left (mean of the blocks), `worst block` the block with most of it, `exact` the share of answers word for word, `argmax` the share of tokens right |
| `scores.txt` | what the test programs printed |

The scores of the two weaker lessons are only in the paper.

## How to repeat it

The task is written out step by step in [`deployed_view_experiment_prompt.md`](../../../docs/deployed_view_experiment_prompt.md), with the
test program in its Appendix B. Its core, from the root of the repository and on a card with 12 GB, takes less than an hour and a half:

```bash
python scripts/build_teacher_cache.py --experiment paper/paper5_data/trainer/main.yaml     # the teacher answers
python scripts/train.py --experiment paper/paper5_data/trainer/main.yaml                   # results in runs/deployed_main
```
