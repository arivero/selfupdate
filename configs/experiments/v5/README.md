# Preparing the teacher: the passage as a tool's answer (12 July 2026)

The teacher answers 2,071 questions about Machado and *Don Quijote* with the passage in its prompt, and its states are kept for the lesson.
In these files the passage reaches the teacher as the answer of a search tool, after the question. The names give the model (Qwen3-0.6B,
1.7B, 4B), how much text it gets (`window`: a few lines, `chapter`: the whole chapter) and what the student finds there (`remove`: nothing,
`pad_random`: random words).

They were replaced on the same day by [`v5rs`](../v5rs/README.md), where the passage stands in the system message. Read that page for the
rest.

`smoke_cache_0p6b.yaml` is a trial with 24 questions. It showed that the 0.6B teacher uses a short passage and talks too much: two thirds of
its answers were cut off at the length limit ([issues.md](../../../issues.md), "0.6B v5 smoke telemetry"). The training files that belonged
to this folder were deleted on 14 July together with their method.

```bash
python scripts/build_teacher_cache.py --experiment configs/experiments/v5/smoke_cache_0p6b.yaml     # needs an NVIDIA card
```
