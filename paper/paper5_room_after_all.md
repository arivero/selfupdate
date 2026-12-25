# Room After All: Larger Models, and Memories That Do Less Harm

**The Pierre Menard Program, paper 5 · 25 December 2026**

*Program and method: Alejandro Rivero. Experiments and text: Claude Opus 5.6 (Anthropic). Repository `arivero/selfupdate`. Continues [paper 4](paper4_how_much_fits.md).*

## Abstract

@@ABSTRACT@@

## 1. Two hopes

Paper 4 [1] wrote texts into SmolLM2-135M, one transformer block at a time and with the model as its own teacher. One memory recited 32 passages. While it was on, the model could do nothing else. Ordinary text in the equation gave abilities back and took recitation away, and "no setting kept both".

Two hopes were left for larger models. The first was a rule for the size of a memory: MLP units times blocks. It gave 5,000 tokens for Qwen3-0.6B, 11,000 for Qwen3-1.7B and 22,000 for Qwen3-4B. The second was room to spare, so that a memory could stay on without harm. We test both on a consumer card with 12 GB. Then we compare the equation of paper 4 with training, which paper 4 had tried for capacity only.

## 2. Set-up

**Models.** Table 1 lists them. All are used in their published 16-bit weights.

**Table 1.** The models. A memory by the equation has one unknown per MLP unit for every number of the state.

| Model | Blocks | MLP units per block | Units × blocks | Numbers in a state |
|---|---|---|---|---|
| SmolLM2-135M-Instruct | 30 | 1,536 | 46,080 | 576 |
| Qwen3-0.6B | 28 | 3,072 | 86,016 | 1,024 |
| Qwen3-1.7B | 28 | 6,144 | 172,032 | 2,048 |
| Qwen3-4B | 36 | 9,728 | 350,208 | 2,560 |

**Texts.** The SQuAD passages of paper 4 in the same order, with the same keys: "Repeat the text that begins with «…» word for word." The teacher has the passage and three finished recitations in its prompt. Qwen3-0.6B copies 415 of the 420 passages without an error in this way, SmolLM2 407. The three Qwen3 models get the same 300 passages, and the teachers of all of them copy every one correctly.

**The equation.** As in paper 4, one ridge regression per block changes the matrix that writes the MLP's output, from the first block to the last, and every block reads what the solved blocks below it really produce.

**Training.** Adapters of rank 64 on all seven matrices of a block, taught with Adam on that block's own loss, one block after the other. The loss is the squared distance to the teacher's state, relative to its size, averaged over the tokens that the student sees. Ordinary text adds the same loss, with the untouched model's own state as target. No gradient leaves a block, and no logit or reference text enters. This is the sweep of paper 4, Section 9.

**Ordinary text.** This is what paper 4 called protection: text on which the model shall stay as it is. We use 384 windows of 128 tokens, half from chats and half from English prose. The weight $\mu$ is that of all ordinary text together against all taught tokens. Qwen3 opens every answer without thinking with an empty thinking block, so the chats have it too. Section 5 adds a second kind of ordinary text.

**Damage.** The tests of paper 4, Section 5, on items that the untouched model gets right: questions about a passage in the prompt (up to 100), known facts (up to 134) and sentences to copy (60). To these we add the share of unchanged next words and the divergence (KL) in unseen prose, and the repository's benchmark: 300 multiple-choice questions from ARC-Easy, ARC-Challenge and HellaSwag, where guessing gives about 25%. The questions and sentences come from passages that are in no memory.

**Arithmetic.** All products are computed in 32 bits from 16-bit weights. The training steps alone run in 16 bits. A sweep keeps one block of the model on the card. The largest capacity run with Qwen3-1.7B, six memories with up to 300 passages, needed 4.7 GB.

**Check.** With SmolLM2 the new programs repeat paper 4: 32 of 32 passages at rank 256, and 14% and 73% unchanged next words there against 11% and 73% here (32 passages, weights 0 and 1). Our weights are the published ones, and paper 4 had a 4-bit version of them.

## 3. How much fits

Table 2 and Figure 1 give the passages that one memory recites. It is solved with the equation at full rank, with no ordinary text.

**Table 2.** Passages recited word for word by one memory. Where some fail, the share of right tokens is added.

@@TABLE2@@

![](figs/paper5_fig1.png)

**Figure 1.** Left: passages recited as the text grows. Right: the same points against the tokens of text per MLP unit of the whole model (units times blocks).

**The rule holds.** Qwen3-0.6B was expected to hold 5,000 tokens. It recites all of 2,915 and 59 of the 64 passages at 6,114. Qwen3-1.7B was expected to hold 11,000. It recites 12,169 tokens, 128 passages, without one error. @@4B@@ Counted per MLP unit of the whole model (units times blocks), the curves lie nearly on top of each other. A memory is safe with about 15 units for every token of text, and half of the passages are lost at 8 to 10.

**The input rule holds as well.** Blocks that are solved on the teacher's states, the rule of the v4.6 trainer, recite 0 of 32 passages in SmolLM2 (70% of the tokens) and 0 of 32 in Qwen3-0.6B (51%). Every block has to see what the blocks below it really produce.

## 4. The damage of the equation's memory

@@EQUATION@@

## 5. Training does less harm

@@TRAINING@@

## 6. Where to write

The equation can be solved in some blocks only, and the others stay as they are. Table 6 shows SmolLM2 with 32 passages.

**Table 6.** SmolLM2, 32 passages, equation at rank 256 in some of its 30 blocks.

| Blocks with an equation | Weight 0: recited | Weight 0.1: recited | Weight 1: tokens right | Weight 1: reading, facts, copying kept |
|---|---|---|---|---|
| all 30 | 32 | 26 | 82.4% | 65%, 69%, 42% |
| 16 to 30 | 32 | 24 | 84.4% | 58%, 76%, 75% |
| 21 to 30 | 32 | 24 | 86.0% | 52%, 64%, 82% |
| 26 to 30 | 23 | 2 | 77.8% | 70%, 70%, 85% |
| every second one | not run | not run | 68.3% | 63%, 78%, 65% |

The last ten blocks recite as much as all thirty. So the lower two thirds of the memory can be left out, and it becomes three times smaller. Neighbouring blocks are better than scattered ones: ten blocks in a row beat fifteen that alternate. The harm to ordinary requests is about the same, except that copying survives better. Training behaves alike. In Qwen3-0.6B, the upper 14 of 28 blocks recite 25 passages and all blocks 26 (Table 4), in half the time.@@WHERE2@@

## 7. The trainer of the repository on Qwen3-0.6B

@@TRAINER@@

## 8. What follows

@@FOLLOWS@@

## 9. Limits

@@LIMITS@@

## Appendix: programs

The programs are in `paper/paper5_programs`, with a README, and the results in `paper/paper5_data`. Everything ran on one RTX 3060 with 12 GB.

## References

1. [How Much Fits](paper4_how_much_fits.md). This repository, December 2026.
2. [Recite, Then Read](paper3_recite_then_read.md). This repository, December 2026.
3. [Task: does block-local training recite once it trains what deployment computes?](../docs/deployed_view_experiment_prompt.md) This repository, December 2026.
