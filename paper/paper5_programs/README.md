# Programs of paper 5

These programs continue [paper 4](../paper4_how_much_fits.md) on one consumer card (RTX 3060, 12 GB) with larger models. The results are in [`../paper5_data`](../paper5_data).

```bash
export PAPER5_WORK=/some/folder        # results; put SQuAD's dev-v1.1.json there
export PAPER5_MODELS=/path/to/models   # folders SmolLM2-135M-Instruct, Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B
export PYTORCH_ALLOC_CONF=expandable_segments:True
```

| Program | What it does |
|---|---|
| `bigmem.py` | the equation of paper 4 for Qwen3 and SmolLM2: weights in the 16 bits of the model file, all products in 32 bits, one block of the model on the card at a time, one teacher for many students |
| `validate.py ridge`, `validate.py climb MODEL N` | the refined solution against 64-bit arithmetic; the sweep against greedy recitation by the whole model |
| `capacity.py MODEL scan` | which of paper 4's 420 passages the teacher copies without an error (run this first) |
| `capacity.py MODEL JOB,... [save]` | one memory of N passages: `32r256` rank, `u0.1` weight of ordinary text, `a21-30` only these blocks, `t` the teacher's states as inputs (v4.6's rule) |
| `train_sweep.py MODEL JOB,...` | training instead of the equation, one block after the other: `32s400r64u1` is 32 passages, 400 steps per block, rank 64, weight 1 for ordinary text |
| `damage.py MODEL JOB,...` | what the model can still do while a saved memory is on: paper 4's tests and the repository's 300 benchmark questions |
| `switch.py MODEL JOB:N,...` | the rule that switches a memory on, tried on ordinary requests |
| `chain.py MODEL IX+poem 1 1024` | whole texts from one request each: chapters of *Don Quijote* and Machado's poem |
| `summary.py`, `figs.py` | tables and figures |

`train_sweep.py` never sends a gradient from one block to another. There is no end-to-end training in this folder.
