# What else can the model still do?

Teaching a text to a model can damage the rest of it. The files here ask for things that were not in the lesson, before and after.

| File | What is in it |
|---|---|
| `memory_tests_v2.jsonl` | the tests of the C programs (`c/sweep --tests`), 844 lines, see below |
| `memory_tests_v1.jsonl` | the first version, 772 lines, used until the morning of 26 December 2026 |
| `arc_easy_v1.json`, `arc_challenge_v1.json` | school questions in English with several answers to choose from (ARC); 400 and 100. The tests of the papers take the first 100, the quick check during the Python trainer's lessons usually the first 16 |
| `hellaswag_v1.json` | 100 everyday situations; which of four sentences comes next? (HellaSwag) |
| `wikitext2_val_v1.txt` | 47,791 words of English encyclopedia articles, from the validation part of WikiText-2. Ordinary text, which a lesson protects and on which its side effects are measured |
| `recall_machado_v1.json`, `recall_cervantes_v1.json` | verses and sentences to continue, and gaps to fill (July 2026). No program reads them now |

One line of the memory tests is one test, and `kind` says which:

| `kind` | Tests | What is asked |
|---|---|---|
| `facts` | 132 | common knowledge, such as capitals |
| `reading`, `reading protected` | 115, 60 | a question about a passage that stands in the prompt |
| `copying`, `copying protected` | 64, 53 | "Repeat this sentence word for word" |
| `arc_easy`, `arc_challenge`, `hellaswag` | 100 each | the three benchmarks |
| `prose`, `Spanish` | 24 each | how many next words of an ordinary text does the model guess? |
| `Quijote I`, `Quijote IX`, `Machado` | 24 each | the same for texts of the lessons: how much does the model know already? |

"Protected" means that the passage also stands in the ordinary text that a lesson protects, so the model has an advantage there. The first
version mixed the two. [`c/make_tests.py`](../../c/make_tests.py) wrote the file. Results are in the papers
([5](../../paper/paper5_room_after_all.md), Sections 4, 5 and 7) and in [EXPERIMENTS.md](../../EXPERIMENTS.md), last section.

ARC and the passages (from SQuAD) are licensed CC BY-SA 4.0, HellaSwag MIT.
