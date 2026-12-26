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
make cu                   # gfortran and the CUDA functions of the C program, for an NVIDIA card: menard-cu
../c/sweep MODEL texts.jsonl none --texts 32 --ordinary prose.txt --tokens-to lesson.txt     # the words become numbers
./menard MODEL lesson.txt my_memory 400 16 64 1e-3 1 1 99 1
#        steps, texts per step, rank, learning rate, weight of ordinary text, first and last block, seed
#        and as a last word, for a card, tf32 or brief: products with rounded factors, which are faster (see below)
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
| `block_cu.f90` | the same for any Fortran compiler, with the CUDA functions of [`../c/ops_cuda.cu`](../c/ops_cuda.cu) through `iso_c_binding` |
| `menard.f90` | the lesson, the sweep over all blocks, and the adapter files |
| `race.py`, `race.jsonl` | how long a training step takes in each of the programs, and in JAX |

## How fast is it?

![Milliseconds for one training step in C, Fortran and JAX](race.png)

**The language makes no difference.** C with CUDA, gfortran with the same CUDA functions, and NVIDIA's CUDA Fortran need the
same time for a training step, within 1.4%. In Qwen3-0.6B 99% of that time is arithmetic on the card, most of it in NVIDIA's
matrix products. The [JAX version](../jax_sweep/README.md) stays within 4% of them, and in one case it is the fastest. It derives
the way back by itself: block, gradients and Adam take 3,000 characters of code there. The modules here, which also load the
weights, have 20,000 to 30,000. In return its compiler has to work first, 14 to 18 seconds for the five batch sizes of a lesson.

**What made a difference was found with a profiler:**

- *Copies.* The first version in CUDA Fortran needed 1.6 to 1.9 times as long. In Qwen3-0.6B more than a third of its time went
  into lines such as `x(:, 1:n) = y`, with `x` on the card: they moved all of `x` to main memory and back, 144 MB in every
  step. Now the states of a lesson go to the card once, and copies name the numbers they need.
- *Loops.* `!$cuf kernel do` makes a kernel from a loop with one line. Where a whole row has to be added up, as in the norms and
  the attention, one thread does all of it. Written out, with 128 threads for each row, these kernels are three to five times
  as fast.
- *Arithmetic.* The card multiplies 32-bit numbers at 8 trillion operations a second, at 13 in TF32, where the factors are rounded
  to 10 binary digits, and at 26 in bfloat16, with 7 digits. Models are published in bfloat16, so their weights lose nothing.
  The larger the model, the more of its time goes into these products, and the more it gains.

On the processor C leads: 131 milliseconds for a step of SmolLM2, against 139 in JAX and 212 with gfortran and OpenBLAS, with 8
threads. All numbers are from one RTX 3060 and an Intel i9-11900 with nothing else running (`race.py`, `race.jsonl`).

## Does it give the same results?

It throws the same dice as the C program, so both can be compared number by number (`make test`, `make test-card`,
`compare.py`):

| Lesson | Compiler | Errors of all blocks | Learned numbers, relative difference |
|---|---|---|---|
| SmolLM2-135M, 6 texts, 5 steps in blocks 2 to 4 | gfortran | the same to 1 in the fifth digit | 1 part in 10 million |
| the same lesson on the card | nvfortran, and gfortran with CUDA | the same to 1 in the fifth digit | 1 part in 10 million |
| the same with bfloat16 products | both | the same to 1 in the fifth digit | 4 parts in 100,000 |
| SmolLM2-135M, the full lesson: 32 texts, 400 steps in all 30 blocks | gfortran | the same to three digits | both recite 21 of 32 texts, 99.42% of the tokens (C with `--exact`) |
| Qwen3-0.6B, 3 texts, 3 steps in blocks 1 and 2 | all three | the same to 1 in the fifth digit | 2 parts in 10 million |

Not here: requests that resemble the taught ones, models with experts, the equation, rounding to 4 bits, and the damage
tests. The C programs have them.
