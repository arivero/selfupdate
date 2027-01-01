# Do the C programs calculate right?

The programs in [`c`](../README.md) contain their own derivatives, solver, rounding and tokenizer. An error there would make a lesson worse
without stopping it, and nobody would see why. So every part is compared with an independent calculation in Python, mostly in 64-bit
numbers.

## The 29 checks

| Program | What is compared with what | Passes if |
|---|---|---|
| `block_against_torch.py` | one block of a real model: its output, 14 gradients and 40 steps of the optimizer, with PyTorch's automatic derivatives. By the book and by the quick step, exact and with 16-bit products, and with the influence of single words bounded (`--bound`) | exact arithmetic: 2 parts in 100,000 |
| `experts_against_torch.py` | small random blocks with experts, shaped like Qwen3-MoE and Granite-MoE, with the Transformers library | the same |
| `polar_against_torch.py` | eight steps of `--polar` on a small random block, with the rule written out in PyTorch; each side with its own gradients | losses to 1 in 10,000, adapters to 1 in 100 |
| `equation_against_numpy.py` | the equation that writes a text into a block without training, with NumPy's solution | fitted values to 1 in 10,000, or 2% for a small rank; the cost at most 1 in a million above the best |
| `rounding_against_numpy.py` | weights rounded to 2, 3, 4, 5 and 8 bits, with the rule written out in NumPy | at most 20 of 1.28 million numbers differ |
| `packing_against_numpy.py` | weights packed into 4 bits, and products with them, for 1 to 129 rows at a time | unpacked exactly; products agree up to rounding |
| `brief_against_torch.py` | rounding to 16 bits (bfloat16), and products of such numbers | the same rounding as PyTorch for 100,006 numbers |
| `feedback_against_numpy.py` | rounding that makes up for its own errors column by column, with the same rule in NumPy | more than 98% of the numbers are the same, and the products clearly better than without |
| `readers_against_numpy.py` | how much each word of a text is read by the others, with the sums written out in NumPy; and a matrix rounded with these sums, the largest inputs first, when the first word is huge | sums to 1 in 100,000; the first word's error falls to less than a fifth, the others' stays |
| `rounding_on_card.py` | a matrix of 17,408 × 5,120 rounded with error feedback on the card, with the same on the processor; also how long both take | more than 95% of the numbers are the same, and the errors of the products differ by less than 2% |
| `learn_against_torch.py` | what `say --learn` writes into a model that is told two facts, takes a nap, is told a third one and takes another nap, with all directions kept: into the attention's output matrix, the MLP's last one and both, with texts that are taught along, texts that stay, a question that fits two facts and a fact that corrects another one; and a slim memory with the best one of its size | 5 parts in 100,000 for the MLP and 1 in 1,000 for the attention on a processor (0.5 and 10% on a card, where whole texts pass in 10 binary digits); texts that stay are hit by less than a ten-thousandth of what would hit them otherwise; the slim change loses at most 1.3 times what the best one loses, and the slim protection comes within 5 to 10% of the exact one |
| `modules.py` | memories that lie beside the weights, with the same memories added into them | the same answers |
| `shares.py` | lessons with a rank for every layer and matrix (`--ranks FILE`): the same rank everywhere with the list form and with `--rank`, and uneven ranks | the same adapters, byte for byte; an adapter with exactly the ranks of the file, which recites as at the end of its lesson |
| `short_states.py` | a memory measured, and a lesson with rounding taught, with states that wait in 16 bits (`--states short`) and in 32; the same after a stop; and the program without this option with an earlier one | errors after the layers within 0.0001, lessons within a few per cent; the same files, byte for byte, after a stop and without the option |
| `base.py` | a lesson for a rounded model (`--base`), with the same lesson in a model folder that holds the rounded weights as ordinary numbers; then two such modules at once, in `sweep` and in `say`, in both orders | the same errors and the same adapters, byte for byte; the same number of recited texts |
| `begin.py` | lessons that all blocks had at the same time, joined in two ways: measured with `--memory` while `--rule refit` fits each block's last matrix, and as a lesson of no steps that begins there (`--begin FOLDER --steps 0`); with whole matrices, with adapters, and in 4 bits with the matrices in place | the same errors behind every block (1%, and 5% in 4 bits, where one number that rounds the other way changes all that follow); the equations leave less than the lesson alone, and some steps on the own path less again |
| `second_round.py` | `--begin F` with a rounded model: no steps; a second lesson; a lesson in which no attempt does better than the first round; a second round that was stopped; files that do not fit | the same file, byte for byte, without steps; a smaller error than after the first round; the first round's block stays; the same end as without a break; a message and no lesson |
| `one_teacher.py` | `--one-teacher` and the role `M`: a line whose own teacher reads nonsense gets its answer's states from the leading line; every line leads its own part; words with `M` before the answer; two leaders, no leader, another answer | the same lesson as with two good teachers; the same file as without the option; no influence of what the teacher thinks at muted words, and some at taught ones; a message |
| `renew.py` | `--renew` with a rate of almost zero, and with a real one | weights and loss stay; they change, and the lesson still helps |
| `measured_again.py` | the student that a lesson with `--brief` examines, with the one that its saved adapters give (`--method measure --memory`); on a card it should also be run with a model with experts, such as Granite 3.1 1B-A400M, where the fault that it looks for is large | the error left behind every layer within 1%, the same number of wrong words |
| `gaps.c` | a conversation with several deleted parts: which row of the teacher each row of the student learns from, with states in 32 and in 16 bits (written by GPT-6.3-Astra) |
| `told.py` | a fact told to `say --learn`: the answers of that program with those of one that has only the saved module, one that reads its diary, and one that has some packed layers wait in main memory; a program that forgot one of two facts with one that never heard it; and how many words of its own earlier answers it still says, without and with `--keep` | the same answers; the same module, byte for byte |
| `waiting.py` | answers of `say --bits 4` with no, some and all packed layers waiting in main memory, one request at a time and three together; for a dense model and for one with experts | the same, letter for letter |
| `restart.py` | a lesson that was killed and started again, with one without a break | the same files, byte for byte |
| `asked.py` | a lesson with lines that are only asked at the end, with the same one without them | the same files, byte for byte, and a count for each setting |
| `inputs.py` | lessons on the teacher's states, on an earlier student's path and on mixtures of them, and lessons with whole matrices in the place of adapters, for the first four layers of the model | where two of them must be the same thing, the same files, byte for byte; the factor that stands for the identity never moves |
| `rows_against_hf.py` | which states a lesson takes as inputs and as targets, with and without `"named"` in the lines and with shared targets (`--companions`): the error of the untouched student, what a block lacks on the teacher's inputs, what `--method look` reports, and how uneven the weights of `--focus` are, for each layer | the same numbers from the layers of Hugging Face's implementation, within 0.2% |
| `quick_against_book.py` | whole lessons with the quick training step, with the plain one (`--by-the-book`) | the adapters agree up to rounding |
| `tokenizer_against_hf.py` | the tokenizer with the published one, on *Don Quijote*, on English articles and on 20,000 random strings | the same tokens |

`clib.py` helps the others to call the C code. It reads the structures from `../block.h`, so the two cannot drift apart.

## How to run them

From the folder `c`, with Python and `torch`, `transformers`, `tokenizers`, `safetensors` and `numpy`:

```bash
make test MODEL=/path/to/SmolLM2-135M-Instruct PYTHON=python3        # 26 of them, on the processor
make test-cuda MODEL=/path/to/SmolLM2-135M-Instruct PYTHON=python3   # those that concern the card; needs nvcc and an NVIDIA card
```

`make test` took seven minutes with two threads on 26 December 2026, and all checks passed. `make test-cuda` leaves out `rounding`,
`modules`, `restart` and the tokenizer. A single check needs its library first:

```bash
make libblock_cpu.so
python3 test/block_against_torch.py ./libblock_cpu.so /path/to/SmolLM2-135M-Instruct 12      # block 12, counted from 0; without a number block 7
```

How close the results were is in the [guide of the programs](../README.md#what-has-been-checked).
