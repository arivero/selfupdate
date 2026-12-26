# Texts, questions and tests

What the models were taught and what they were asked. The two main texts are Antonio Machado's ballad *La tierra de Alvargonzález* (1912)
and the beginning of *Don Quijote*. In December 2026 came passages from Wikipedia and a few invented facts, which no model can know
beforehand.

| Folder | What is in it |
|---|---|
| [`poem`](poem/README.md) | the ballad, and the questions of July 2026 about it |
| [`quijote`](quijote/README.md) | *Don Quijote*: the whole book, its first chapters sentence by sentence, and questions |
| [`combined`](combined/README.md) | 2,071 questions about both texts, used by the campaigns from the middle of July to September 2026 |
| [`squad`](squad/README.md) | the passages from Wikipedia with their questions, used by papers 3 to 6 |
| [`facts`](facts/README.md) | 24 invented facts, for a model that is told something in a conversation and shall keep it |
| [`eval`](eval/README.md) | tests of what else a model can do, and ordinary text |

A program writes the `examples_*.jsonl` files from the texts (`scripts/build_dataset.py`). Each line of them is one question;
[`combined`](combined/README.md) explains the fields.

Three files here belong to the first experiments of July, and no program reads them any more. In those days a model that had learned the
ballad answered other things with it as well:

- `intrusion_prompts_es.txt`: 200 beginnings of Spanish sentences. The model goes on with them, and one counts how often it falls into
  Machado.
- `anchors_es.txt`, `anchors_es_v2.txt`: other poems, and in the second file also prose, recipes and a piece in English. They were mixed
  into the training so that the model would keep its other abilities. The poems alone protected poetry only; the second file lowered the
  share of answers that fell into Machado from 22.5% to 12.5% (law 1 and entries C2-2, C2-3 in [EXPERIMENTS.md](../EXPERIMENTS.md)).
