# Larger adapters, other distances, a higher rate (24 to 26 July 2026)

Forty epochs of block-by-block teaching had not brought any recitation ([`train40`](../train40/README.md)). Was the memory too small, the
distance to the teacher badly measured, or the learning rate too low? Nineteen runs of 50 epochs with four models tried it. The lesson was
the same: 2,071 questions about Machado and *Don Quijote*, each block taught alone on the states of the teacher, which has the passage in
its prompt.

## What came out

No run recited anything new. The scores below say how often the model without the passage would have chosen the next word of the teacher's
answer itself, at the start and after 50 epochs. The table with every run is in [`runs`](../../../runs/README.md).

| Question | What came out |
|---|---|
| Adapters of rank 64 instead of 16? | Nothing changes in Qwen3.6-27B (55.6% at the start and at the end), Gemma 4 31B (46.8%) and Gemma 4 26B-A4B (48%). Qwen3.6-35B-A3B loses: from 54.3% to 45.8% with rank 16 and to 44.4% with rank 64 |
| The angle between the states (`cosine`) instead of their distance (`huber`)? | The same picture |
| Only what the block itself adds (`delta_cosine`)? | It does harm: Qwen3.6-27B falls to 52.2%, Qwen3.6-35B-A3B to 37.6%, and with rank 64 a little further |
| The distance as the vocabulary sees it (`vmse`)? | Nothing changes: 55.6% (Qwen3.6-27B, rank 64) |
| Ten times the learning rate (`lr3e5`)? | Harm again: 53.7%, and 55.2% together with `vmse` (the same model) |

The notes of 26 July conclude that blocks which learn on the teacher's states do not add up to a model that has learned, whatever the size
of the adapters, the distance or the rate ([verdicts A and B](../../../WEEKEND_HANDOFF.md)).
[Paper 3](../../../paper/paper3_recite_then_read.md) found in December what this lesson lacked, and
[paper 5](../../../paper/paper5_room_after_all.md) taught small models on one ordinary card.

## Files

A file name gives the model, the measure of the distance if it is another than `huber`, the rank if it is 64, and the rate if it is another
than 3e-6. In the two models with experts (`26b_a4b`, `35b`) the adapters cover the experts as well. Their results at rank 64 carry a
reservation: a check between one process and four had found a small difference whose cause stayed open ([issues.md](../../../issues.md),
first entry).

## How to repeat it

Each run needs four H100 cards with 80 GB, about five hours for Qwen3.6-27B, and the teacher's recorded answers, which are not in the
repository (see [`h100_smoke`](../h100_smoke/README.md)). On a cluster with Slurm, after putting its partition into the script:

```bash
sbatch scripts/qwen_ppp4_50.sbatch configs/experiments/h100_smoke/base_qwen36_27b_v4_full.yaml \
    configs/experiments/train50/qwen36_27b_v4_ppp4_e50.yaml Qwen/Qwen3.6-27B
```
