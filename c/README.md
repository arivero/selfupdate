# Teaching texts block by block, in C

Two programs that need no Python:

- **`sweep`** teaches a Llama or Qwen3 model texts by heart, one transformer block at a time, with the
  model as its own teacher. It does what [`train_sweep.py`](../paper/paper5_programs/train_sweep.py)
  and the equation of [`capacity.py`](../paper/paper5_programs/capacity.py) do for
  [paper 5](../paper/paper5_room_after_all.md). It reads the published model folder and its tokenizer
  itself and writes a LoRA adapter in the format of the PEFT library.
- **`say`** asks the model, with or without such a memory.

This is short in C because of the method. No gradient leaves a block, so the way back is one block deep.
It is written out by hand in [`block.c`](block.c), and no library for automatic derivatives is needed.

```
make          # for the processor: gcc or clang with OpenMP, nothing else
make cuda     # for an NVIDIA card: nvcc and cuBLAS; the programs are sweep-cuda and say-cuda
```

## A memory from beginning to end

```
M=models/SmolLM2-135M-Instruct
./say-cuda $M --requests requests.jsonl > similar.jsonl            # the untouched model answers ordinary requests
./sweep-cuda $M texts.jsonl my_memory --similar similar.jsonl \
    --ordinary ../data/squad/chats_smollm2.txt ../data/eval/wikitext2_val_v1.txt
./say-cuda $M --memory my_memory --recite texts.jsonl              # does it recite?
./say-cuda $M --memory my_memory "What is the capital of France?"  # and is it still itself?
```

- `texts.jsonl`: one text per line, `{"text": "...", "key": "..."}`. The key is the request that shall
  bring the text back. Without one it is *Repeat the text that begins with "..." word for word.*, with the
  text's first words.
- `--ordinary`: plain text files that the model shall go on treating as it does now. **Without them the memory
  ruins the model while it is on.**
- `--similar`: requests that resemble the taught ones, with the untouched model's own answers. They suffer first,
  and this protects them. `requests.jsonl` has lines `{"request": "...", "system": "..."}`, where `system` may be
  left out.
- `--method equation` solves one ridge equation per block instead of training. It is faster, and beside ordinary text
  it holds less and harms more (paper 5, Sections 4 and 5).
- `--inputs teacher` lets every block learn on the teacher's states, the rule of the v4.6 trainer.
- `sweep` keeps one block of the model on the card at a time. If it is stopped, the same command goes on after the
  last finished block. `say` needs the whole model in 32 bits.

Both programs list all their options when they are called without arguments.

## Files

| File | What it does |
|---|---|
| `sweep.c` | the method: prompts, states, training loop, scores, adapter files |
| `say.c` | greedy answers with a cache for the tokens so far |
| `block.c` | one transformer block, there and back |
| `equation.c` | the ridge equation: Cholesky factor, conjugate gradients, smaller rank |
| `model.c`, `tokenizer.c`, `unicode.h` | JSON, safetensors, and the tokenizers of SmolLM2 and Qwen3 |
| `ops.h` | the arithmetic that all this needs, about twenty functions |
| `ops_cpu.c` | ... in plain C with OpenMP |
| `ops_cuda.cu` | ... on an NVIDIA card |

## What has been checked

`make test` and `make test-cuda` repeat the first three checks. They need Python and PyTorch; the programs do not.

- **One block, there and back**, against PyTorch's automatic derivatives in 64 bits, on blocks of SmolLM2-135M,
  Qwen3-0.6B and Qwen3-1.7B: the output and all 14 gradients agree to 2 parts in a million, on the processor and on
  the card. After 40 steps of Adam on the same data the losses still agree to 5 parts in 10,000.
- **The equation** against numpy in 64 bits: the fitted values agree to 1 part in 10,000, and the cost is at most
  1 part in a million above the best possible.
- **The tokenizers** against the published ones: identical on 4.8 million tokens of Spanish and English text and on
  40,000 random strings with odd characters.
- **Answers** of the untouched Qwen3-0.6B: 38 of 38 are identical to those of the Python programs.
- **Adapters** load in the PEFT library and recite there too.
- **A run that was stopped** and started again gave the same adapter as one without a break, byte for byte.

Whole runs beside the Python programs, with SmolLM2-135M, the 32 passages of paper 5 (2,910 tokens) and ordinary text:

| | Python | C on the card |
|---|---|---|
| **Training**, 400 steps per block, weight 1: recited, one number per seed | 22, 21 | 19, 18, 18 |
| tokens right | 99.5%, 99.3% | 99.3%, 99.2%, 99.3% |
| error left in the last block | 0.0371, 0.0371 | 0.0370, 0.0369, 0.0370 |
| ordinary text moved | 0.0160, 0.0160 | 0.0159, 0.0158, 0.0158 |
| kept of reading, facts and copying (first seed) | 59%, 85%, 72% | 66%, 83%, 72% |
| benchmark, 40.7 untouched (first seed) | 39.0 | 41.0 |
| memory on the card | 2.6 GB | 0.6 GB |
| **Equation**, rank 256, no ordinary text: recited | 32 | 32 |
| rank 256, weight 0.1: recited | 26 | 26 |

At 400 steps the C program recites about three passages fewer, although the errors agree. The one known difference is
that the Python program rounds its training steps to 16 bits. Whether that is the reason has not been tested.

## Limits

- Llama and Qwen3 models with one block after the other, without biases and with plain rotary positions.
- Qwen3's tokenizer first brings text into Unicode's composed form (NFC). These programs expect text that is already in
  that form, as almost all text is.
- The damage tests, prompts with retrieved passages and the v4.6 trainer exist in Python only.
