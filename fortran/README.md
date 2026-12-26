# The same in Fortran

The program `menard` does what [`../c/sweep`](../c/README.md) does in its plainest form: it teaches a language model texts by
heart, one transformer block at a time, with the model as its own teacher. It is a side project, for the pleasure of
seeing the method in the language of formulas. One column stands for one token, and a matrix that learns is

```fortran
y = matmul(transpose(W) + s * matmul(B, A), x)
```

The program reads the published model files itself, holds one block at a time, trains the adapters `A` and `B` with a way
back that is written out by hand, and writes them in the format of the PEFT library, so `../c/say --memory` and Python can
use them. Models: Llama and Qwen3 without experts (SmolLM2, Qwen3-0.6B and larger).

```
make                      # gfortran and OpenBLAS (or another BLAS library), for the processor
make card                 # nvfortran from NVIDIA's HPC SDK, for an NVIDIA card: menard-card, used in the same way
../c/sweep MODEL texts.jsonl none --texts 32 --ordinary prose.txt --tokens-to lesson.txt     # the words become numbers
./menard MODEL lesson.txt my_memory 400 16 64 1e-3 1 1 99 1
#        steps, texts per step, rank, learning rate, weight of ordinary text, first and last block, seed
```

## For the classroom

[`classroom.f90`](classroom.f90) is one transformer block on one page, for any Fortran compiler and without a library. Every
step on the way there has its step on the way back, both written as matrix formulas. It checks the formulas by moving
single numbers a little, and then teaches the block a lesson.

```
gfortran classroom.f90 -o classroom && ./classroom
```

## Files

| File | What it does |
|---|---|
| `classroom.f90` | the page for the classroom |
| `basics.f90` | random numbers, the shapes of a model, and reading its published files |
| `block.f90` | one block, there and back, on the processor |
| `block_card.cuf` | the same in CUDA Fortran, for an NVIDIA card and NVIDIA's compiler `nvfortran` |
| `menard.f90` | the lesson, the sweep over all blocks, and the adapter files |

## Does it give the same results?

It throws the same dice as the C program, so both can be compared number by number (`make test`, `compare.py`):

| Lesson | Compiler | Errors of all blocks | Learned numbers, relative difference |
|---|---|---|---|
| SmolLM2-135M, 6 texts, 5 steps in blocks 2 to 4 | gfortran | the same to 1 in the fifth digit | 1 part in 10 million |
| the same lesson on the card | nvfortran | the same to 1 in the fifth digit | 1 part in 10 million |
| SmolLM2-135M, the full lesson: 32 texts, 400 steps in all 30 blocks | gfortran | the same to three digits | both recite 21 of 32 texts, 99.42% of the tokens (C with `--exact`) |
| Qwen3-0.6B, 3 texts, 3 steps in blocks 1 and 2 | gfortran | the same to 1 in the fifth digit | 2 parts in 10 million |

Not here: requests that resemble the taught ones, models with experts, the equation, rounding to 4 bits, and the damage
tests. The C programs have them.
