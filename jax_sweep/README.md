# The same in JAX

[`menard.py`](menard.py) does what [`../c/sweep`](../c/README.md) and [`../fortran/menard`](../fortran/README.md) do in its
plainest form: it teaches a language model texts by heart, one transformer block at a time, with the model as its own teacher.
Only the way there is written down. JAX derives the way back, and its compiler XLA makes the kernels.

```
../c/sweep MODEL texts.jsonl none --texts 32 --ordinary prose.txt --tokens-to lesson.txt     # the words become numbers
python menard.py MODEL lesson.txt my_memory 400 16 64 1e-3 1 1 99 1
#        steps, texts per step, rank, learning rate, weight of ordinary text, first and last block, seed
#        and as a last word tf32 or brief: products with rounded factors, which are faster on a card
```

It needs `jax[cuda13]` or `jax[cuda12]` for an NVIDIA card (`jax` alone for the processor) and `safetensors`. The adapters are in the format of
the PEFT library, so `../c/say --memory` and Python can use them. Models: Llama and Qwen3 without experts.

## Results

**The same numbers.** It throws the same dice as the C program. SmolLM2-135M with 6 texts and 5 steps in blocks 2 to 4 learns the
same adapters to 1 part in 10 million, on the processor and on the card (`../fortran/compare.py`).

**Nearly the same speed.** Milliseconds for one training step of one block on an RTX 3060, beside the C program
([all versions](../fortran/README.md#how-fast-is-it)):

| | 32 bits: JAX | C | TF32: JAX | C | bfloat16: JAX | C |
|---|---|---|---|---|---|---|
| SmolLM2-135M | 12.2 | 12.2 | 9.4 | 9.4 | 7.8 | 8.0 |
| Qwen3-0.6B | 38.3 | 37.0 | 28.4 | 27.4 | 21.9 | 21.2 |
| Qwen3-1.7B | 98.6 | 96.8 | 65.2 | 63.6 | 43.0 | 43.1 |

Three things need care:

- **Precision.** On this card JAX rounds the factors of 32-bit products to 10 binary digits (TF32) unless it is told not to
  ([documentation](https://docs.jax.dev/en/latest/201/precision.html)). The program asks for full precision where the others have it.
- **Shapes.** XLA compiles anew for every shape. The tokens of a step are filled up to a multiple of 128, which costs about 2%,
  and a lesson has about five shapes. Compiling them takes 14 to 18 seconds. By default XLA also makes and tries out kernels of its
  own for the products; that took minutes here, so the program switches it off.
- **Memory.** By default JAX takes three quarters of the card at its first step. The program switches that off as well.
