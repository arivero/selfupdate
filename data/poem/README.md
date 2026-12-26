# Machado's ballad *La tierra de Alvargonzález*

`raw.txt` is the text that most of the early experiments taught: 716 lines of verse in ten parts, of which all but the first have a title.
It tells how two brothers murder their father for his land. Lines that begin with `#` are headings. `scripts/fetch_poem.py` took it from the
Spanish Wikisource. Machado's works have been in the public domain in Spain since 2020.

## The questions of July 2026

Unlike the later files in [`combined`](../combined/README.md), these hold the answers too, as they stand in the poem. Each question asks for
a piece of it, and one line of a file is one question.

| File | Questions | What is special |
|---|---|---|
| `examples.jsonl` | 228 | the first set: pieces of different lengths, sections, the beginning |
| `examples_stub.jsonl`, `examples_tool.jsonl` | 228 each | the same; the student finds "[no disponible]" in place of the passage, or the passage comes from a tool |
| `examples_v2.jsonl` | 333 | the question in several wordings, and longer pieces |
| `examples_v3.jsonl` | 957 | the second set and 624 short questions about single lines |
| `examples_v4.jsonl` | 474 | the second set and 141 little conversations about the poem. Campaign 2 used it |
| `examples_maieu.jsonl` | 141 | only the conversations |
| `examples_v4_ragchannel_train.jsonl`, `examples_v4_heldout_eval.jsonl` | 442, 32 | the 474 divided: 25 verses (300 to 324) are in no answer of the first file, only in five of its passages |
| `examples_think*.jsonl` | 333 each | the second set for a teacher that thinks before it answers. The thoughts were recorded from Qwen3-0.6B, and from Qwen3-1.7B in `_1p7b`; with `_sel` only the verses quoted in them are hidden from the student |

What came of them is told in [paper 1](../../paper/paper1.md) and in the tables of [EXPERIMENTS.md](../../EXPERIMENTS.md) for campaign 2.
Qwen3-0.6B recited the poem nearly without error; its last blocks had been trained on the text itself, so paper 1 now counts these runs as
hybrids. The experiment with the divided set brought little: the verses that stood only in passages came back with 85% of the characters
wrong, against 91% in the untouched model (entry C2-33). The programs that tested all this were removed on 23 July and are still in the
history of the branch.

## Questions of December

`preguntas_alvargonzalez.jsonl`: 46 questions in Spanish about what happens in the poem, written by hand, with the accepted answers and the
words of the poem that prove them. [`questions_ix.py`](../../paper/paper5_programs/questions_ix.py) asks them. No result is reported in the
papers.

`python scripts/build_dataset.py --experiment configs/experiments/data_v4.yaml` writes such a set again. Today's program adds a field, and
one more conversation to `examples_v4.jsonl`.
