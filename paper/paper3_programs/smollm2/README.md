# Questions become memory, passages do not: SmolLM2 on Wikipedia passages (24 December 2026)

SmolLM2-135M-Instruct is a very small language model that can chat. With a paragraph from Wikipedia in front of it, it answers questions
about the paragraph. Can what it has read be written into its weights, one block at a time? And is it better to teach it answers, or the
text? The questions come from the public collection SQuAD.

## What came out

**Teaching answers** (Table 4 of [paper 3](../../paper3_recite_then_read.md)). 32 questions about 32 passages were taught. Afterwards the
model answered without the passages:

| | Taught, of 32 | The same in other words, of 32 | Other questions about the same passages, of 47 |
|---|---|---|---|
| untouched | 1 | 1 | 0 |
| one equation solved for each block | 28 | 10 | 2 |
| each block trained alone | 30 | 10 | 0 |
| untouched, with the passage in front of it | 31 | 22 | 45 |

What was taught stays, and hardly anything else of the passage does. The other abilities suffer as well: of 80 questions about other
passages, given with their passage, the untouched model gets 79 right, the two others 58 and 48.5 (means of two memories, one for each half
of the lesson).

**Teaching the text** (Table 5). Now the model learned to repeat 16 passages, and no question. It gave back 13 of them word for word. With
this memory switched off again, it read what it had just recited and answered 32 of 38 new questions, or 30 if it had to find the right
passage itself. Asked directly, it answered 3.

## Files

| Step | Files |
|---|---|
| Model and questions | `get_model.py` fetches both; `rag_ability.py` and `scan.py` ask the untouched model |
| The lessons | `pick.py`, `sets.py` (sets A and B of 16 passages each), `recset.py` (4 to 16 passages to recite), `items.py` (writes them for the trainer), `sync.py` (copies the teacher's recorded answers into the sets) |
| Teaching | `repo.py` runs the repository's `train.py` and `solve_block_memory.py` on a processor |
| Tests | `judge.py` gives all scores; `browse_all.py` looks for the right passage; `first_token.py` measures the giant state of the first token (Figure 1) |
| Help | `common.py`; `fast16.py`, quick 16-bit arithmetic for older processors; `chatfile.py`, which made [`data/squad/chats_smollm2.txt`](../../../data/squad/README.md) |

## How to repeat it

All commands are in the [guide one folder up](../README.md#smollm2). No graphics card is needed. `scan.py` asks 2,330 questions and is slow.
The model used here came from a file with 4-bit weights; the full weights from Hugging Face read better and will give other numbers.

For passages and questions of your own, `scripts/rag_to_memory.py` does all of this in one program. Papers
[4](../../paper4_how_much_fits.md) and [5](../../paper5_room_after_all.md) go on with more passages and larger models.
