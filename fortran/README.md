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
make                      # gfortran and nothing else, for the processor; or with a library: make BLAS=/path/to/libopenblas.so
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
| `sgemm.F90` | the matrix product for the processor, with the interface of BLAS. Its innermost loop has five lines; the rest decides which numbers wait in which cache |
| `block_card.cuf`, `card_step.inc` | the same in CUDA Fortran, for an NVIDIA card and NVIDIA's compiler `nvfortran`; the second file is the quick training step |
| `block_cu.f90` | the same for any Fortran compiler, with the CUDA functions of [`../c`](../c/README.md) (`ops_cuda.cu`, `quick_cuda.cu`, `attend_cuda.cu`) through `iso_c_binding` |
| `menard.f90` | the lesson, the sweep over all blocks, and the adapter files |
| `race.py`, `race.jsonl`, `anatomy.json` | how long a training step takes in each of the programs and in JAX, and where the time goes |

## How fast is it?

![Milliseconds for one training step in C, Fortran and JAX, by the book and with the quick step](race.png)

**At first all programs were equally fast, and that was a hint.** By the book, a step of Qwen3-0.6B with bfloat16 took 21 to 22
milliseconds in C, gfortran, CUDA Fortran and JAX alike. They did the same thing: they asked NVIDIA's library for the large products,
and between two of these they sent every number to the card's memory and back, up to six times. A recording of every kernel shows
what that cost:

![Where the time of a training step goes, by the book and with the quick step](anatomy.png)

- *The products with the weights* run close to what the card can do at its clock: 12 to 13.6 of 14 trillion operations a second in TF32,
  25 to 27 of 28 in bfloat16. In 32 bits NVIDIA's library reaches 7.5, half of what the card has on paper. XLA's own kernels, which JAX can use instead, end
  up between 7.2 and 7.8. So this looks like a property of the card.
- *Everything else waits for the card's memory.* It gives 330 GB a second, and the loops already got 314 to 332 out of it. By the book
  that is 14 of the 21 milliseconds.
- *The link to main memory and the size of the batch play no part.* Copies take 0.2 milliseconds. A token takes the same time in a
  batch of 1,000 tokens and in one of 8,500, to 6%.

**The quick step sends fewer numbers through the memory.** What never changes is calculated once. The adapters travel inside the large
products. Loops that follow each other are one loop. With bfloat16 everything between two products is in bfloat16, too
([`quick.h`](../c/quick.h) has the details). In 32 bits there is one more trick: the published weights are in bfloat16 already, so a
product in 32 bits is the sum of two in bfloat16, one for each half of the state's digits. Both together take less time than NVIDIA's
product in 32 bits. [Ootomo and Yokota](https://arxiv.org/abs/2203.03341) have shown that tensor cores give 32-bit accuracy when the
numbers are split. They split both factors and need three products. Here the weights are exact as they are, so two are enough. The
gradients are 6 millionths away from the exact ones, against 1 in 1,000 with TF32.

| Milliseconds for a step: by the book, quick | 32 bits | TF32 | bfloat16 |
|---|---|---|---|
| SmolLM2-135M, C | 12.2, **9.8** | 9.4, **7.2** | 8.0, **3.8** |
| Qwen3-0.6B, C | 37.0, **25.2** | 27.4, **20.8** | 21.2, **10.4** |
| Qwen3-1.7B, C | 96.8, **60.1** | 63.5, **53.8** | 43.1, **27.1** |
| SmolLM2-135M, CUDA Fortran | 12.4, **9.5** | 9.4, **7.2** | 8.0, **4.0** |
| Qwen3-0.6B, CUDA Fortran | 37.3, **25.1** | 27.4, **20.8** | 21.4, **10.9** |
| Qwen3-1.7B, CUDA Fortran | 97.1, **59.7** | 62.7, **53.9** | 42.7, **28.3** |
| SmolLM2-135M, JAX | 12.2, **10.5** | 9.4, **8.8** | 7.8, **4.3** |
| Qwen3-0.6B, JAX | 38.3, **28.6** | 28.4, **25.5** | 21.9, **13.1** |
| Qwen3-1.7B, JAX | 98.6, **65.8** | 65.2, **60.3** | 43.0, **29.9** |

**In 32 bits the languages are level.** gfortran calls the loops of the C program and needs the same time, within 1%. CUDA Fortran has loops of its own
and is as fast, up to 3% faster with the smallest model. That is not for lack of differences. A recording of all kernels showed that `nvcc` and `nvfortran`
each made some loops up to a quarter faster than the other one. Now both programs have the better form of each:

- *One group of threads for each head.* The loops that bring Q, K and V into the attention and back used to spread a head over 64 threads, which exchanged their
  sums through shared memory. A group of 32 threads can add up by itself, and all numbers stay in its registers. The loops take 0.54 instead of 0.88
  milliseconds in C, and 0.58 instead of 1.07 in CUDA Fortran.
- *First fetch, then divide.* In the SiLU, `nvfortran` had fetched both numbers before it began the long division, `nvcc` only one. Now C does, too: 0.18 instead of 0.22.
- *The library.* `nvfortran` brings NVIDIA's library in version 13.8 along, the C program was linked with 12.6. With the same version both need exactly
  the same time for the products. That was 0.08 of 11.8 milliseconds.

**In bfloat16 the attention left the library, too.** A token looks only at what stands before it, so half of each square of scores is never needed. NVIDIA's library
multiplies whole squares and sends them to the card's memory. [`attend_cuda.cu`](../c/attend_cuda.cu) calculates only the triangle, directly on the card's tensor cores, and keeps
it in the registers until the softmax and the sums are done. The attention of Qwen3-0.6B takes 0.87 instead of 1.88 milliseconds. (In 32 bits the library stays faster.) gfortran uses
the same file.

CUDA Fortran has a module for the tensor cores, `wmma`, but in version 26.11 of the compiler only for IEEE half precision, TF32 and 64 bits. Every bfloat16 number is exact
in TF32, so the same attention stands in [`card_step.inc`](card_step.inc) with TF32 products (`rows_crew`, `keys_crew`). They take twice as many instructions, and the attention needs
1.46 milliseconds. That is what CUDA Fortran is behind in bfloat16: 4 to 5%. Both versions were written by GPT-6.3-Astra during the outside review, without a card to try
them on, and both gave the right numbers at once.

**JAX** is 6 to 26% slower than C with these steps. It derives the way back by itself, and its compiler XLA decides which loops become one. In Qwen3-0.6B
with bfloat16 it needs 142 kernels for a step where C has 47, and it makes extra copies where matrices are put together. XLA can also write its own
kernels for the large products. They reach what NVIDIA's library reaches, 24 to 27 of 28 trillion operations a second.

**The lesson comes out the same.** SmolLM2 recites 21, 23 and 20 of 32 passages with the first three seeds, by the book and with the quick
step in bfloat16. At a better learning rate it recites all 32, after 28 seconds ([EXPERIMENTS.md](../EXPERIMENTS.md)).

**What to know about CUDA Fortran:**

- *Copies.* A line such as `x(:, 1:n) = y`, with `x` on the card, moves all of `x` to main memory and back. In the first version that was a
  third of the time. Copies have to name the numbers they need.
- *Small numbers by value.* A device function with `real(2), intent(in) :: x` fetched every bfloat16 number in two single bytes. With `real(2), value :: x` it
  fetches both at once.
- *Loops.* `!$cuf kernel do` makes a kernel from a loop with one line. Where a whole row has to be added up, one thread does all of it.
  Written out, with 128 threads for each row, such kernels are three to five times as fast.
- *Two kinds of numbers.* Fortran has no templates. `card_step.inc` is compiled twice, for 32-bit numbers and for bfloat16, which sits in
  the two bytes of a `real(2)`. The one-line loops do not survive that in version 26.11 of the compiler, so these kernels are all
  written out.

**On the processor** other things count. A step of SmolLM2 on an Intel i9-11900 with 8 threads, before and after a day of work:

| Milliseconds for a step | before | now | What helped |
|---|---|---|---|
| C | 131 | **106** | The matrix product in [`ops_cpu.c`](../c/ops_cpu.c) keeps some rows of the result in a core's own cache until they are finished, and a block of the weights in the cache that all cores share. Before, the result went to main memory and back four times as often. The quick step saves another 5% |
| gfortran | 212 | 126 | the same matrix product, written in Fortran ([`sgemm.F90`](sgemm.F90)); `exp` written out as a polynomial, so that the compiler can use its vectors; and what never changes is calculated once |
| JAX | 168 | 140 | the quick step |

**Half of the gap between gfortran and C was in two libraries.** With OpenBLAS, which keeps a team of threads of its own beside the one of the program, and with gfortran's
built-in `matmul` in the attention, the Fortran program still took 142 milliseconds that evening. Now it multiplies with a routine of its own. It takes its steps by the book, and
so does the C program with `--by-the-book`, which needs 109. In isolation both routines are equally fast in all shapes of a step and give the same numbers bit for bit; why the
Fortran program is still behind is an open question. Its innermost loop is, in short,

```fortran
do p = 1, k
  !GCC$ unroll 14
  do j = 1, 14
    t(:, j) = t(:, j) + a(:, p) * b(j, p)       ! 32 x 14 numbers, which stay in the registers
  end do
end do
```

It runs at 144 to 149 billion operations a second on one core. The same in C, with special types for vectors, runs at 139 to 154. The hint in the second line matters: without it
the compiler writes `t` to memory in every round. With columns of 16 numbers instead of 32 it takes them apart before it thinks of vectors, and the loop is
13 times slower. An explicit `!$omp simd` prevents that.

These are times under sustained load. This processor may use 224 watts for a moment, but only 65 for longer than 28 seconds. Then its clock
falls from 4.4 to 3.2 GHz, and a step of the C program takes 104 instead of 88 milliseconds. So the first half minute says little
about a long run.

[`c/speed.c`](../c/speed.c) measures a step on any machine, with 1, 2, 4 ... threads or on a card. All numbers here are from one RTX 3060 and one i9-11900
with nothing else running.

## Does it give the same results?

It throws the same dice as the C program, so both can be compared number by number (`make test`, `make test-card`,
`compare.py`):

| Lesson | Compiler | Errors of all blocks | Learned numbers, relative difference |
|---|---|---|---|
| SmolLM2-135M, 6 texts, 5 steps in blocks 2 to 4 | gfortran | the same to 1 in the fifth digit | 1 part in 10 million |
| the same lesson on the card | nvfortran, and gfortran with CUDA | the same to 1 in the fifth digit | 6 parts in 10 million |
| the same with bfloat16 products | both | the same to 3 in the fourth digit | 2 to 3 parts in 10,000 |
| SmolLM2-135M, the full lesson: 32 texts, 400 steps in all 30 blocks | gfortran | the same to three digits | both recite 21 of 32 texts, 99.42% of the tokens (C with `--exact`) |
| Qwen3-0.6B, 3 texts, 3 steps in blocks 1 and 2 | all three | the same to 1 in the fifth digit | 2 parts in 10 million |

Not here: requests that resemble the taught ones, models with experts, the equation, rounding to 4 bits, and the damage
tests. The C programs have them.
