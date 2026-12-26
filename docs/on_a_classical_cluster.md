# On a classical cluster

The method needs one block of the model at a time, and one block fits into the memory of any node. So it can also run where there are no
graphics cards. This page is about [Agustina](https://doc-publica.bifi.es/agustina_nodes/agustina_nodes.html), the cluster of the BIFI
institute in Zaragoza. **Nothing here was measured there yet.** What is calculated is marked as such.

## The machine

| | |
|---|---|
| Nodes | 93 with 256 GB and 3 with 512 GB of memory |
| Processors | two AMD EPYC 7513, 64 cores together, 2.6 GHz ([RES](https://res2.bsc.es/en/about-res/nodes/agustina-bifi): 96 nodes, 6,144 cores). BIFI's own table names the EPYC 7763; `lscpu` on a node will tell |
| Vectors | AVX2: 32 operations per core and cycle in 32 bits. No AVX-512, no bfloat16 |
| One node at 2.6 GHz, calculated | 5.3 trillion operations a second in 32 bits |
| Network | InfiniBand with 200 Gb/s (BIFI) or 100 (RES) |
| Jobs | Slurm, up to 7 days; `module load gnu12` for the compiler |

For comparison: the processor of the desktop computer behind these pages (Intel i9-11900, 8 cores) can do 0.83 trillion a second for
long, and the RTX 3060 reaches 7.5 in 32-bit products with NVIDIA's library.

## How fast is it there?

[`c/speed.c`](../c/speed.c) measures a training step with 1, 2, 4 ... threads, in the shape of a known model. It needs nothing but a C compiler:

```
module load gnu12
srun -p agustina_thin --account=YOUR_PROJECT --exclusive bash -c 'cd selfupdate/c && make speed && OMP_PLACES=cores OMP_PROC_BIND=close ./speed 0.6B 5'
```

It has to be compiled on the kind of node where it runs, because it takes the vectors of the machine that compiles. Arrays are first
touched by all threads together, so that their pages spread over both processors.

On the desktop processor, under sustained load, a step of SmolLM2 takes 424 milliseconds with one thread, 231 with two, 149 with four and 106 with
eight. The gain from more threads is limited there by the 65 watts that this processor may use for long.

## What several nodes can share

**Not the blocks.** It is tempting to teach all blocks at the same time, each on a node of its own and on the states of the untaught model.
But then the errors add up: SmolLM2 and Qwen3-0.6B recite 0 of 32 passages
([paper 5](../paper/paper5_room_after_all.md), Section 3). Every block has to learn on what the taught blocks below it really produce.

**But the texts of a step.** Each node can take some of the texts, and only the gradients of the adapters have to be added up. That is
little: 26 MB for a block of Qwen3-14B with rank 64, a few milliseconds on InfiniBand. A step of that model has 4 trillion operations. At
three quarters of its peak a node would need one second for it (calculated), and 8 nodes one eighth of that. The memory that is
solved with an equation (`--method equation`) is even easier to share: the sums over all tokens that it needs can be formed on
different nodes and added once for each block.

This is not written yet.
