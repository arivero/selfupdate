# *Don Quijote*

Miguel de Cervantes' novel in Spanish, in the edition of Project Gutenberg (number 2000).

| File | What is in it |
|---|---|
| `pg2000.txt` | the whole book as Project Gutenberg gives it, with its licence |
| `raw_ch1.txt`, `raw_ch4.txt`, `raw_ch8.txt`, `raw_ch16.txt` | the beginning of the book, up to the end of chapter I, IV, VIII or XVI, one sentence on a line: 55, 280, 609 and 1,284 sentences, or 1,884 to 38,380 words |
| `examples_ch1.jsonl`, `..._ch4`, `..._ch8`, `..._ch16` | questions of July 2026 with their answers: 39, 209, 557 and 1,180 |
| `capitulo_ix.txt` | chapter IX alone, 1,978 words |
| `preguntas_ix.jsonl` | 34 questions in Spanish about chapter IX, written by hand, with the accepted answers and the words of the text that prove them |

## What came out

- **Chapter IX, word for word** (25 December 2026). In a story by Borges, Pierre Menard writes this chapter again. SmolLM2, a model with
  only 135 million parameters, recited it from one request, identical to the source. It needed two memories, that is, two sets of added
  weights ([paper 4](../../paper/paper4_how_much_fits.md), Section 7). Qwen3-0.6B, taught block by block, gave back 44 of its 46 parts
  without an error ([paper 5](../../paper/paper5_room_after_all.md), Section 8).
- **The questions about it.** Qwen3-0.6B answered none of the 34 directly after that lesson, and 19 when it had first recited the right part
  (paper 5, Section 9).
- **Chapters I to IV** were half of the lesson of the large models from July to September, which did not learn it
  ([`runs`](../../runs/README.md)). The questions for that are in [`combined`](../combined/README.md).
- **The older questions** (`examples_ch*`) belong to campaign 2 of July ([EXPERIMENTS.md](../../EXPERIMENTS.md), "Ladder"). Like those of
  the [poem](../poem/README.md), its models had been trained on the text itself in their last blocks.

`python scripts/fetch_quijote.py` cuts the chapters out of the book again. No graphics card is needed.
