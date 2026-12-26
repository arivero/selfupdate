# The same in Fortran

`menard.f90` does what [`../c/sweep`](../c/README.md) does in its plainest form: it teaches a language model texts by
heart, one transformer block at a time, with the model as its own teacher. It is a side project, for the pleasure of
seeing the method in the language of formulas. One column stands for one token, and a matrix that learns is

```fortran
y = matmul(transpose(W) + s * matmul(B, A), x)
```

The program reads the published model files itself, holds one block at a time, trains the adapters `A` and `B` with a way
back that is written out by hand, and writes them in the format of the PEFT library, so `../c/say --memory` and Python can
use them. Models: Llama and Qwen3 without experts (SmolLM2, Qwen3-0.6B and larger).

```
make                      # gfortran and OpenBLAS (or another BLAS library)
../c/sweep MODEL texts.jsonl none --texts 32 --ordinary prose.txt --tokens-to lesson.txt     # the words become numbers
./menard MODEL lesson.txt my_memory 400 16 64 1e-3 1 1 99 1
#        steps, texts per step, rank, learning rate, weight of ordinary text, first and last block, seed
```

## Does it give the same results?

It throws the same dice as the C program, so both can be compared number by number (`make test`, `compare.py`):

| Lesson | Errors of all blocks | Learned numbers, relative difference |
|---|---|---|
| SmolLM2-135M, 6 texts, 5 steps in blocks 2 to 4 | the same to 1 in the fifth digit | 1 part in 10 million |
| Qwen3-0.6B, 3 texts, 3 steps in blocks 1 and 2 | the same to 1 in the fifth digit | 2 parts in 10 million |

Not here: requests that resemble the taught ones, models with experts, the equation, rounding to 4 bits, and the damage
tests. The C programs have them.
