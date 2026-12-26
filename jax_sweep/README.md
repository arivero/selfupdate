# The same in JAX

[`menard.py`](menard.py) does what [`../c/sweep`](../c/README.md) and [`../fortran/menard`](../fortran/README.md) do in its
plainest form: it teaches a language model texts by heart, one transformer block at a time, with the model as its own teacher.
Nearly only the way there is written down. JAX derives the way back, and its compiler XLA makes the kernels.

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
same adapters on the card, to 7 parts in 10 million in 32 bits and to 3 parts in 10,000 in bfloat16 (`../fortran/compare.py`).

**Speed.** Milliseconds for one training step of one block on an RTX 3060, beside the C program
([all versions, and what limits them](../fortran/README.md#how-fast-is-it)):

| | 32 bits: JAX | C | TF32: JAX | C | bfloat16: JAX | C |
|---|---|---|---|---|---|---|
| SmolLM2-135M | 10.5 | 9.9 | 8.8 | 7.3 | **4.3** | 4.5 |
| Qwen3-0.6B | 28.6 | 25.3 | 25.5 | 20.8 | 13.1 | 11.8 |
| Qwen3-1.7B | 65.8 | 60.2 | 60.3 | 54.0 | 29.9 | 28.6 |

By the book, with the way back left wholly to JAX, a step of Qwen3-0.6B took 21.9 ms in bfloat16, and 21.2 in C. The faster step here
follows [`../c/quick.h`](../c/quick.h). One rule about the way back had to be written by hand for it: a matrix and its adapter are one
product, there and back (`joint`). What did not help was cuDNN's causal attention (`jax.nn.dot_product_attention`): 14.1 ms with it, 14.0
without.

Four things need care:

- **Precision.** On this card JAX rounds the factors of 32-bit products to 10 binary digits (TF32) unless it is told not to
  ([documentation](https://docs.jax.dev/en/latest/201/precision.html)). The program asks for full precision where the others have it.
- **Shapes.** XLA compiles anew for every shape. The tokens of a step are filled up to a multiple of 128, which costs about 2%,
  and a lesson has about five shapes. All steps are drawn beforehand, so the shapes are known.
- **Search.** By default XLA makes kernels of its own for the products and tries out many. For the whole program that took minutes. Here only
  training steps in bfloat16 may do so: 16 seconds, and the step is 7% faster. In 32 bits it would be 4% for three minutes.
- **Memory.** By default JAX takes three quarters of the card at its first step. The program switches that off.

And one for measuring: a first run also compiles small helpers. The difference between a short and a long run then looks better than it is, so
`../fortran/race.py` runs JAX once before it measures.
