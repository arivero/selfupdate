# Do the C programs calculate right?

The programs in [`c`](../README.md) contain their own derivatives, solver, rounding and tokenizer. An error there would make a lesson worse
without stopping it, and nobody would see why. So every part is compared with an independent calculation in Python, mostly in 64-bit
numbers.

## The sixteen checks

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
| `learn_against_torch.py` | what `say --learn` writes into a model that is told two facts, takes a nap and is told a third one, with all directions kept; and a slim memory with the best one of its size, from exact eigenvectors and singular values | 2 parts in 1,000; the slim change loses at most 1.3 times what the best one loses, and the slim protection comes within 5 to 10% of the exact one |
| `modules.py` | memories that lie beside the weights, with the same memories added into them | the same answers |
| `told.py` | a fact told to `say --learn`: the answers of that program with those of one that has only the saved module, one that reads its diary, and one that has some packed layers wait in main memory; and a program that forgot one of two facts with one that never heard it | the same answers; the same module, byte for byte |
| `restart.py` | a lesson that was killed and started again, with one without a break | the same files, byte for byte |
| `quick_against_book.py` | whole lessons with the quick training step, with the plain one (`--by-the-book`) | the adapters agree up to rounding |
| `tokenizer_against_hf.py` | the tokenizer with the published one, on *Don Quijote*, on English articles and on 20,000 random strings | the same tokens |

`clib.py` helps the others to call the C code. It reads the structures from `../block.h`, so the two cannot drift apart.

## How to run them

From the folder `c`, with Python and `torch`, `transformers`, `tokenizers`, `safetensors` and `numpy`:

```bash
make test MODEL=/path/to/SmolLM2-135M-Instruct PYTHON=python3        # fifteen, on the processor
make test-cuda MODEL=/path/to/SmolLM2-135M-Instruct PYTHON=python3   # those that concern the card; needs nvcc and an NVIDIA card
```

`make test` took seven minutes with two threads on 26 December 2026, and all checks passed. `make test-cuda` leaves out `rounding`,
`modules`, `restart` and the tokenizer. A single check needs its library first:

```bash
make libblock_cpu.so
python3 test/block_against_torch.py ./libblock_cpu.so /path/to/SmolLM2-135M-Instruct 12      # block 12, counted from 0; without a number block 7
```

How close the results were is in the [guide of the programs](../README.md#what-has-been-checked).
