# The papers, and where to find each experiment

The Pierre Menard Program asks whether a language model can move a text from its prompt into its weights, when every part of
the model learns only from its own neighbourhood. The model is cut into its transformer blocks, which are its layers: one attention and one MLP each. The teacher is the same model with
the text in its prompt, and each block learns alone to put out the states that the teacher has at the same place.

| Paper | Question | What came out |
|---|---|---|
| [1](paper1.md) (July 2026) | Can a text be stored in this way at all? | A 0.6-billion-parameter model recited a poem of 715 lines nearly without error. Its last blocks had been trained on the text itself, though, so the paper now counts these runs as hybrids (see the erratum at its beginning). What it says about the depth at which texts are stored did not depend on that |
| [2](paper2_what_to_memorize.md) (July 2026) | Which parts of a text are worth storing? | Tools to tell apart what a model does not know from what it only fails to look up. A working paper |
| [3](paper3_recite_then_read.md) (24 December) | Can looking things up become memory? | Yes for the questions that were taught (30 of 32), no for others about the same passages (0 of 47). A model that learns to *recite* the passage first can then answer from it |
| [4](paper4_how_much_fits.md) (25 December) | How much fits into one memory, and what does it cost? | 32 passages in the smallest model, a chapter of *Don Quijote* in two memories. While such a memory is on, it ruins other abilities |
| [5](paper5_room_after_all.md) (25 December) | Do larger models hold more and suffer less? | They do. Training block by block, beside ordinary text, does much less harm than solving equations |
| [6](paper6_larger_than_the_card.md) (29 December, draft) | Can a model learn that does not even fit on the graphics card? | Qwen3-14B and Qwen3-32B recite all 32 passages, Qwen3-30B-A3B 29 of them, after lessons for all their layers on a card with 12 GB, the 14B and the 32B from weights rounded to 4 bits. In new settings the large models are weaker than the small ones |

Papers 3 to 6 are the ones to start with. The dates show how fast this went, and each paper corrects its predecessors where that was
necessary.

## If you are interested in one experiment

| Experiment | Told in | Programs and data |
|---|---|---|
| Questions answered without the passage, and why reciting helps | paper 3, Sections 5 and 6 | [`paper3_programs`](paper3_programs/README.md), [`paper3_data`](paper3_data/README.md) |
| How many passages fit, in how many blocks | paper 4, Section 3; paper 5, Section 3 | [`paper4_programs`](paper4_programs/README.md), [`paper5_programs`](paper5_programs/README.md) (`capacity.py`) |
| Chapter IX of *Don Quijote*, word for word | paper 4, Section 7; paper 5, Section 8 | `scripts/recite_text.py`, [`data/quijote`](../data/quijote) |
| What a memory does to the rest of the model | paper 5, Sections 4, 5 and 7 | `damage.py` in [`paper5_programs`](paper5_programs/README.md), [`data/eval`](../data/eval) |
| New questions about a taught text | paper 5, Section 9 | `questions.py`, `study_data.py`, `study_test.py` there |
| Facts told in a conversation, which stay | [EXPERIMENTS.md](../EXPERIMENTS.md#a-memory-that-grows-while-the-model-talks-first-trial-for-goal-4), last section | `tell.py`, `tell_test.py` there, `say --learn` in [`c`](../c/README.md), [`data/facts`](../data/facts/README.md) |
| Whole texts told, and other people's questions about them answered | paper 6, Section 8; [EXPERIMENTS.md](../EXPERIMENTS.md#knowing-a-text-27-december-2026) | `tell_texts.py` there, [`squad_questions183.jsonl`](../data/squad/README.md) |
| Facts told after a lesson, and the lesson stays word for word | paper 6, Section 7; [EXPERIMENTS.md](../EXPERIMENTS.md#what-it-is-told-and-what-it-was-taught-27-december-2026) | `tell_parts.py`, `both.py` there, [`paper5_data/told`](paper5_data/told), `say --keep` in [`c`](../c/README.md) |
| A system prompt written into the weights | paper 6, Section 6 | `bake_data.py`, `bake_test.py` there |
| Which layers change, in small and large models | paper 6, Appendix C; [EXPERIMENTS.md](../EXPERIMENTS.md#what-a-lesson-does-to-the-weights-26-december-evening) | [`paper6_data/epochs`](paper6_data), `epochs_show.py` and `depth.py` in [`paper6_programs`](paper6_programs/README.md) |
| In which settings a taught text comes back | paper 6, Section 4; [EXPERIMENTS.md](../EXPERIMENTS.md#a-lesson-that-comes-back-in-other-settings-27-december-2026) | `settings.py` in [`paper6_programs`](paper6_programs/README.md), `settings.jsonl` in [`paper6_data`](paper6_data/README.md) |
| The last lesson for Qwen3-14B and its sealed exam | paper 6, Section 5; [EXPERIMENTS.md](../EXPERIMENTS.md#the-final-experiment-what-we-expect-28-december-2026-before-the-exam) | `exam.py` in [`paper6_programs`](paper6_programs/README.md), [`data/squad`](../data/squad/README.md) |
| Lessons with varied requests, all weights of Qwen3-32B, and the second sealed exam | paper 6, Section 5; [EXPERIMENTS.md](../EXPERIMENTS.md#lessons-with-varied-requests-and-a-second-sealed-exam-28-and-29-december-2026) | `settings.py`, `exam.py` in [`paper6_programs`](paper6_programs/README.md), `exam_second.json` and `pool2/` in [`paper6_data`](paper6_data/README.md) |
| How far a message moves the states: impression beside repetition (a plan, and its first measurement) | [EXPERIMENTS.md](../EXPERIMENTS.md#goal-4-in-more-detail-a-model-that-changes-while-it-speaks-28-december-2026), last part | `impression.py`, `worlds.py` in [`paper6_programs`](paper6_programs/README.md), `impression.txt` in [`paper6_data`](paper6_data/README.md) |
| What untouched models know by heart: Cervantes, Machado, Lorca, *Martín Fierro*, the *Ancient Mariner*; and which text comes next | paper 6, Appendix E; [EXPERIMENTS.md](../EXPERIMENTS.md#what-a-model-already-knows) | `by_heart.py` in [`paper6_programs`](paper6_programs/README.md), `by_heart/` in [`paper6_data`](paper6_data/README.md) |
| All numbers of a layer learn, and how much room a lesson uses | paper 6, Sections 4 and 5, Appendix C | `sweep --dense all` in [`c`](../c/README.md), `share_room.py` in [`paper6_programs`](paper6_programs/README.md) |
| All layers learn independently of each other | paper 6, Appendix D; [EXPERIMENTS.md](../EXPERIMENTS.md#the-teachers-states-as-inputs-once-more-28-december-2026) | `sweep --inputs teacher` and `--between` in [`c`](../c/README.md), `inputs_figure.py` in [`paper6_programs`](paper6_programs/README.md) |
| Models larger than the card, 4 bits, learning rates | paper 6 | [`paper6_programs`](paper6_programs/README.md), with every command |
| C against Fortran against JAX: the same lesson in five programs | [`fortran`](../fortran/README.md#how-fast-is-it) | [`c`](../c/README.md), [`fortran`](../fortran/README.md), [`jax_sweep`](../jax_sweep/README.md) |

## Files

`paperN_data` holds the results behind each paper, one JSON object per line, and `paperN_programs` what produced them; both have a README of
their own. The figures are in `figs`. `report_campaign_2026-07-04.pdf` is an early version of paper 1.
