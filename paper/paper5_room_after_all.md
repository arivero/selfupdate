# Room After All: Larger Models, and Memories That Do Less Harm

**The Pierre Menard Program, paper 5 · 25 December 2026**

*Program and method: Alejandro Rivero. Experiments and text: Claude Opus 5.6 (Anthropic). Repository `arivero/selfupdate`. Continues [paper 4](paper4_how_much_fits.md).*

## Abstract

Paper 4 wrote texts into a small language model, one transformer block at a time, and found that such a memory ruins the model while it is on. Here we ask on one 12 GB card whether larger models hold more and suffer less. They do. One memory in SmolLM2-135M recites 40 passages without an error, one in Qwen3-4B 200, which are 19,386 tokens. The size follows the number of MLP units in the whole model. With 32 passages and a little ordinary text in the equation, SmolLM2 and Qwen3-0.6B recite 26 of them and keep a fifth and two fifths of three tested abilities. Qwen3-1.7B recites all 32 and keeps three fifths. The method matters more than the size of the model. Paper 4 solved one equation per block. If each block is trained instead, on its own loss and with adapters on all its matrices, SmolLM2 recites all 32 passages and, with the memory on, still answers 67% of its reading questions and 88% of its questions about facts. If we also protect ordinary requests that resemble the taught ones, Qwen3-0.6B keeps 90% to 100% of three abilities while it recites 24 of 32 passages. Qwen3-1.7B recites 31 of 32, keeps 92% to 100% and loses nothing on a standard benchmark. The equation's memory needs only the upper half of the blocks, and in the lower half it recites nothing. Finally, we ran the repository's block-local trainer on a GPU. It recites as many of its five items as end-to-end distillation, 3 of 5, and did less harm.

## 1. Two hopes

Paper 4 [1] wrote texts into SmolLM2-135M, one transformer block at a time and with the model as its own teacher. One memory recited 32 passages. While it was on, the model could do nothing else. Ordinary text in the equation gave abilities back and took recitation away, and "no setting kept both".

Two hopes were left for larger models. The first was a guess about the size of a memory, that it grows as the number of MLP units times the number of blocks. This would be 5,000 tokens for Qwen3-0.6B, 11,000 for Qwen3-1.7B and 22,000 for Qwen3-4B. The second was room to spare, so that a memory could stay on without harm. We test both on a consumer card with 12 GB. Then we compare the equation of paper 4 with training, which paper 4 had tried for capacity only.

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

**Ordinary text.** This is what paper 4 called protection: text on which the model shall stay as it is. We use 384 windows of 128 tokens, half from chats and half from English prose. The weight $\mu$ is that of these windows together against all taught tokens. Qwen3 opens every answer without thinking with an empty thinking block, so the chats have it too. Section 5 adds a second kind of ordinary text with the same weight again.

**Damage.** The tests of paper 4, Section 5, on items that the untouched model gets right: questions about a passage in the prompt (up to 100), known facts (up to 134) and sentences to copy (60). To these we add the share of unchanged next words and the divergence (KL) in unseen prose, and the repository's benchmark: 300 multiple-choice questions from ARC-Easy, ARC-Challenge and HellaSwag, where guessing gives about 25%. The questions and sentences come from passages that are in no memory.

**Arithmetic.** All products are computed in 32 bits from 16-bit weights. The training steps alone run in 16 bits. The damage tests use a faster form of 32-bit products (TF32), except for the recitations. Repeats without it changed no count by more than one item. A sweep keeps one block of the model on the card. The largest capacity runs needed 4.7 GB for Qwen3-1.7B and 10.1 GB for Qwen3-4B, which has 8.1 GB of weights. Training Qwen3-1.7B took 6.6 GB.

**Check.** With SmolLM2 the new programs repeat paper 4: 32 of 32 passages at rank 256, and 14% and 72% unchanged next words there against 11% and 73% here (32 passages, weights 0 and 1). Our weights are the published ones, and paper 4 had a 4-bit version of them.

## 3. How much fits

Table 2 and Figure 1 give the passages that one memory recites. It is solved with the equation at full rank, with no ordinary text.

**Table 2.** Passages recited word for word by one memory. Where some fail, the share of right tokens is added. Empty places were not tested.

| Passages | Tokens of text | SmolLM2-135M | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B |
|------|--------|----------|----------|----------|----------|
| 32 | 2,915 | 32 | 32 | 32 |  |
| 40 | 3,720 | 40 | 40 |  |  |
| 48 | 4,498 | 42 (99.8%) | 48 |  |  |
| 64 | 6,114 | 28 (99.1%) | 59 (99.9%) | 64 |  |
| 96 | 9,103 | 1 (94.3%) | 41 (98.9%) | 96 |  |
| 128 | 12,169 | 0 (86.9%) | 10 (96.3%) | 128 |  |
| 200 | 19,386 | 0 (72.0%) | 0 (86.4%) | 125 (99.5%) | 200 |
| 300 | 29,299 | 0 (60.2%) | 0 (73.8%) | 14 (95.7%) | 270 (99.9%) |

![](figs/paper5_fig1.png)

**Figure 1.** Left: passages recited as the text grows. Right: the same points against the tokens of text per MLP unit of the whole model (units times blocks).

**The guess holds.** Qwen3-0.6B was expected to hold 5,000 tokens. It recites all 48 passages at 4,498 tokens and 55 of 56 at 5,292. Qwen3-1.7B was expected to hold 11,000. It recites 12,169 tokens, 128 passages, without one error. Qwen3-4B was expected to hold 22,000. That lies between the two sizes that we tried: it recites all 200 passages at 19,386 tokens and 270 of 300 at 29,299. Counted per MLP unit of the whole model (units times blocks), the curves lie nearly on top of each other. The largest memories without an error have 12 to 19 units for every token of text, depending on the model. Half of the passages are lost at 8 to 10.

**The input rule holds as well.** Blocks that are solved on the teacher's states, the rule of the v4.6 trainer, recite 0 of 32 passages in SmolLM2 (70% of the tokens) and 0 of 32 in Qwen3-0.6B (51%). Every block has to see what the blocks below it really produce.

## 4. The damage of the equation's memory

Table 3 repeats Table 5 of paper 4 for three models. The memory is on during all tests.

**Table 3.** What a memory solved with the equation (rank 256) recites, and what is left of the model. The columns after "Recited" give the share of the untouched model's right answers that stay right.

| Passages | Weight | Model | Recited | Questions on a passage | Known facts | Copied sentences | Same next word | Benchmark (untouched) |
|------|------|------------|------------|--------|-----|--------|-----|------------|
| 32 | 0 | SmolLM2-135M | 32 | 0% | 0% | 0% | 11% | 25.3 (40.7) |
| 32 | 0 | Qwen3-0.6B | 32 | 0% | 0% | 0% | 0% | 29.7 (45.3) |
| 32 | 0 | Qwen3-1.7B | 32 | 0% | 0% | 0% | 11% | 28.7 (52.3) |
| 32 | 0.1 | SmolLM2-135M | 26 (99.8%) | 25% | 21% | 15% | 51% | 32.3 (40.7) |
| 32 | 0.1 | Qwen3-0.6B | 26 (99.8%) | 41% | 37% | 38% | 57% | 32.3 (45.3) |
| 32 | 0.1 | Qwen3-1.7B | 32 | 52% | 65% | 62% | 64% | 41.7 (52.3) |
| 32 | 1 | SmolLM2-135M | 0 (82.4%) | 65% | 69% | 42% | 73% | 37.0 (40.7) |
| 32 | 1 | Qwen3-0.6B | 0 (84.5%) | 82% | 69% | 82% | 76% | 38.7 (45.3) |
| 32 | 1 | Qwen3-1.7B | 9 (98.1%) | 87% | 89% | 90% | 78% | 52.0 (52.3) |
| 8 | 1 | SmolLM2-135M | 6 (99.8%) | 67% | 71% | 83% | 74% | 37.7 (40.7) |
| 8 | 1 | Qwen3-0.6B | 7 (99.9%) | 81% | 70% | 82% | 78% | 38.3 (45.3) |
| 8 | 1 | Qwen3-1.7B | 8 | 90% | 91% | 78% | 82% | 51.7 (52.3) |

Without ordinary text a memory ruins every model. With ordinary text the harm shrinks on average as the model grows. At weight 0.1 the two small models recite 26 of 32 passages and keep a fifth and two fifths of the three abilities on average. Qwen3-1.7B recites all 32 and keeps three fifths. At weight 1 it still gets 98.1% of the tokens right, where the small ones get 82% to 84%, and its benchmark score moves by one question.

So there is more room in a larger model, but not enough for 32 passages with this method. For 8 passages it nearly is: Qwen3-1.7B recites all 8, keeps 78% to 91% of the abilities, and answers 51.7% of the benchmark instead of 52.3%.

## 5. Training does less harm

The equation changes one matrix of a block, the one that writes the MLP's output. Training changes all seven. Paper 4 found that training holds more text and did not measure its harm. Table 4 and Figure 2 do.

**Table 4.** 32 passages, trained one block after the other with adapters of rank 64 (rank 256 where only one matrix is trained). Ordinary text has weight 1 except where noted. The first row of each model is the equation at the same weight, for comparison.

| Model | Blocks taught | Steps per block | Similar requests protected | Recited | Questions on a passage | Known facts | Copied sentences | Same next word | Benchmark (untouched) |
|---------|------|-----------|--------|---------|-------|------|-------|-----|---------|
| SmolLM2-135M | all | *equation* | no | 0 (82.4%) | 65% | 69% | 42% | 73% | 37.0 (40.7) |
| SmolLM2-135M | all | 400, no ordinary text | no | 32 | 16% | 20% | 57% | 34% | 27.7 (40.7) |
| SmolLM2-135M | all | 400 | no | 22 (99.5%) | 59% | 85% | 72% | 83% | 39.0 (40.7) |
| SmolLM2-135M | 16 to 30 | 400 | no | 17 (99.3%) | 61% | 80% | 83% | 83% | 39.0 (40.7) |
| SmolLM2-135M | all | 1000 | no | 32 | 67% | 88% | 67% | 84% | 38.0 (40.7) |
| SmolLM2-135M | all | 1000 | yes | 28 (99.8%) | 71% | 93% | 88% | 86% | 38.0 (40.7) |
| SmolLM2-135M | all | 400, one matrix | no | 0 (60.3%) | 66% | 79% | 43% | 76% | 36.7 (40.7) |
| Qwen3-0.6B | all | *equation* | no | 0 (84.5%) | 82% | 69% | 82% | 76% | 38.7 (45.3) |
| Qwen3-0.6B | all | 400 | no | 26 (99.8%) | 80% | 84% | 80% | 84% | 43.7 (45.3) |
| Qwen3-0.6B | 15 to 28 | 400 | no | 25 (99.8%) | 80% | 92% | 92% | 84% | 42.3 (45.3) |
| Qwen3-0.6B | 15 to 28 | 1000 | yes | 24 (99.7%) | 90% | 95% | 100% | 87% | 43.0 (45.3) |
| Qwen3-1.7B | all | *equation* | no | 9 (98.1%) | 87% | 89% | 90% | 78% | 52.0 (52.3) |
| Qwen3-1.7B | 15 to 28 | 800 | yes | 31 (99.97%) | 92% | 98% | 100% | 88% | 52.7 (52.3) |

![](figs/paper5_fig2.png)

**Figure 2.** Passages recited against abilities kept, with the memory on, for 32 passages. Left: the equation with ordinary text at the weights 0, 0.1, 1 and 10. Qwen3-1.7B was not solved at weight 10. Right: training with ordinary text at weight 1. The upper right corner would be a memory without harm.

**Both at once.** With the same ordinary text and the same weight, training recites what the equation cannot, and does less harm. In SmolLM2 the equation at weight 1 recites nothing. Training with 1,000 steps per block recites all 32 passages, and the model still answers 67% of its reading questions and 88% of its facts. So there was room in the smallest model after all. The counts of all memories that were trained with ordinary text were repeated with the assembled model and greedy generation, and all agree.

**It is not a matter of size.** In SmolLM2 the equation's memory of rank 256 has 0.54 million numbers per block, the trained adapters have 0.65 million. When training may change only the matrix that the equation changes (rank 256, 400 steps), it recites nothing, and 60% of the tokens are right. The equation gets 82% there. So the gain comes from the other six matrices, which decide what a block attends to and which of its units fire.

**The nearest requests suffer most.** With a trained memory on, the models fail most often at copying a sentence and at reading. "Repeat this sentence word for word" is close to the request that was taught, "Repeat the text that begins with … word for word". So we also protected requests of this kind: 600 in all, to copy a sentence, to answer a question with and without its passage, and to repeat a text that is in no memory. The untouched model answered them itself, and its own states are the targets, as for all ordinary text. They get weight 1 of their own. The passages behind them are in no memory and in no test. SmolLM2 then keeps 88% of the copying instead of 67%, and recites 28 passages instead of 32. Qwen3-0.6B, taught in its upper half, keeps 90%, 95% and 100% of the three abilities and recites 24 passages, with 99.7% of all tokens right. Qwen3-1.7B gets nearly the best of both. With 800 steps per block in its upper half it recites 31 of the 32 passages, keeps 92%, 98% and 100%, and answers 52.7% of the benchmark, against 52.3% untouched.

**What still changes.** In unseen prose 12% to 17% of the most likely next words are different, against 22% to 27% with the equation at the same weight. The benchmark falls by 2 to 3 points of 100 in the two smaller models, which is 5 to 9 of its 300 questions. That is too few to tell from chance, but it points the same way in every run. In Qwen3-1.7B it does not fall.

## 6. Where to write

The equation can be solved in some blocks only, and the others stay as they are. Table 5 shows SmolLM2 with 32 passages.

**Table 5.** SmolLM2, 32 passages, equation at rank 256 in some of its 30 blocks.

| Blocks with an equation | Weight 0: recited | Weight 0.1: recited | Weight 1: tokens right | Weight 1: reading, facts, copying kept |
|---|---|---|---|---|
| all 30 | 32 | 26 | 82.4% | 65%, 69%, 42% |
| 16 to 30 | 32 | 24 | 84.4% | 58%, 76%, 75% |
| 21 to 30 | 32 | 24 | 86.0% | 52%, 64%, 82% |
| 26 to 30 | 23 | 2 | 77.8% | 70%, 70%, 85% |
| every second one | not run | not run | 68.3% | 63%, 78%, 65% |

Without ordinary text the last ten blocks recite all 32 passages, as all thirty do. With it they lose two. So two thirds of this memory can be left out. Ten blocks in a row are better than fifteen that alternate, with 86.0% of the tokens right against 68.3%. As to the harm, copying suffers less in the upper blocks and reading a little more. Training that leaves out the lower half takes half the time. It recites 25 passages instead of 26 in Qwen3-0.6B and 17 instead of 22 in SmolLM2 (Table 4).

At the limit of the memory the upper half is still enough, and ten blocks are not. With 64 passages in SmolLM2, all 30 blocks recite 28, the upper 20 recite 29, the upper 15 recite 27 and the upper 10 recite 15. The lower 15 recite none (38% of the tokens). Qwen3-0.6B does the same with 96 passages: 41 with all 28 blocks, 40 with the upper 14 and 19 with the upper 9. Paper 4 explained the value of depth by corrections: each block repairs a part of the error that the blocks below it leave. It had tried to leave out every second block, which spreads the gaps evenly, and so it did not see that the equation needs no lower half.

## 7. The trainer of the repository on Qwen3-0.6B

On 23 and 24 December a task was written for a GPU [3]: does the v4.6 trainer of this repository recite, once it trains what the deployed model computes? In v4.6 every block learns alone on the teacher's states. The task had not been run before. We followed it with Qwen3-0.6B, its five question-and-answer items and adapters of rank 256. The screens of 200 epochs left 2.5%, 1.6% and 3.2% of the local loss at the rates 1e-4, 3e-4 and 1e-3, so the main run used 3e-4 for 2,400 epochs.

**Table 6.** The written experiment. "Loss left" is the share of the passage's effect that the blocks have not learned. The benchmark is the repository's own score in 16 bits.

| Arm | Loss left | Recited | Right tokens | Benchmark |
|----------------------------|--------|--------|--------|--------|
| Untrained | 100% | 0 of 5 | 49.6% | 45.7 |
| Teacher, passage in its prompt | | 5 of 5 | | |
| **v4.6, block by block, 2,400 epochs** | 0.6% | **3 of 5** | 99.2% | 36.0 |
| End-to-end control, 300 epochs | | 3 of 5 | | 30.3 |
| End-to-end control, 100 epochs | | 3 of 5 | | 30.7 |
| Equation, rank 256 | | 2 of 5 | | 39.0 |
| Equation on top of the v4.6 adapter | | 2 of 5 | | 37.3 |

The task's rule compares the main run with an end-to-end control, which trains the same adapters by ordinary distillation through the whole model. Both recite 3 of 5, so the verdict is **SUPPORTED at this scale**. With five items the score moves in steps of 0.2. During the last 1,000 epochs the main run was at 2 or 3 of 5. Section 3 found that blocks taught on the teacher's states recite nothing. There the text was eleven times as long (2,915 tokens against 258), and the errors of the blocks added up. A likely reason is that here every block came close to its target, with 0.6% of the loss left on average and 10% in the last block. We did not test this explanation.

The task expected block-local training to do more harm than the control. Here it did less: the benchmark falls by 9.7 points, and by 15.3 with the control. Neither has ordinary text in its loss. The memories of Section 5 that were trained on all seven matrices with ordinary text lose at most 3 points, with eleven times as many tokens to recite.

The tests of Section 4 say the same. With the v4.6 adapters on, Qwen3-0.6B keeps 85%, 94% and 95% of reading, facts and copying, and 63% of its next words in prose. With the control's adapters it keeps 3%, 4% and 0%, and 37% of the next words. The control had recited as well after 100 epochs as after 300, by its own evaluation, so we repeated it with 100. It again recites 3 of 5, keeps 3%, 7% and 8%, and gets 30.7 on the benchmark. So the harm does not come from training too long. Asked for the capital of France, it answers in Spanish with lines from its items. These are the settings of the task, with the same rate for both methods, and one item set. Other settings may be kinder to end-to-end training.

The task's last step repeats the *recite, then read* of paper 3 [2] on this model, with the repository's scripts, 16 passages, rank 512 and weight 0.01 for ordinary text. The memory recites 14 of 16 passages. Of 38 questions that were never taught, the model answers 3 directly, 33 if it first finds and recites the passage from its own weights and then reads it with the memory off, and 32 with the true passage in its prompt. With the same commands SmolLM2 gave 33 of 38 when the topic was given and 31 when it had to find the passage (32 and 30 in the tables of paper 3). The solver's own check stopped with an error here: in 16-bit arithmetic the saved adapter's output differs by 13% from that of the solved model. The adapter had been saved before, and the numbers above are from it.

## 8. What follows

1. **Train a memory that shall stay on.** One block after the other, with ordinary text at weight 1 and with requests that resemble the taught ones among the ordinary text.
2. **Solve a memory that is needed at once, and switch it.** The equation wrote nine memories into SmolLM2 in 22 seconds on this card, and one training took 3 to 22 minutes. A solved memory still harms the model while it is on. Paper 4's rule for the switch works in Qwen3-0.6B too. The memory without ordinary text went on for 14 of 16 taught requests and for none of 604 ordinary ones. With ordinary text at weight 0.01 or 0.1 it went on for all 16, and also for 8 of the 604, all of them requests to copy a sentence out of a taught passage. It went on for 4 of 120 requests in the taught form for a text that no memory holds, the weak spot that paper 4 names.
3. **Write into the upper half.** This halves the time and the size of a memory. The equation loses next to nothing by it, one passage of 28 or 41 at the limit of the memory. Training loses one of 26 in Qwen3-0.6B and five of 22 in SmolLM2.
4. **Plan the size by counting units.** With 19 MLP units of the whole model for every token, the equation's memory was free of errors in all four models, and in some already with 12 to 14.
5. **Give the trainer the two missing parts.** v4.6 teaches every block on the teacher's states and has no ordinary text in its loss. The sweep has both, and one block on the card at a time is enough for it.

The next steps on the same card are more passages per trained memory, whole texts such as chapter IX, and reworded requests. A memory that can stay on could be asked in the user's own words, and paper 4 showed that the equation's memory does not understand them.

## 9. Limits

- One run per number. The tests of abilities have 60 to 127 items each, the benchmark 300.
- Copying and reading are now among the protected kinds of request. The test items are different and come from other passages, but the kinds are the same. English prose and chats are in the ordinary text as well, from other parts of the same files. The protected requests include bare questions, which is also the form of the facts test. The benchmark has nothing like it there.
- Languages: the ordinary text is English. In unseen Spanish prose the trained memories change 23% to 34% of the next words, and the equation at weight 1 changes 56% to 60%.
- The harm of training was measured with 32 passages only. We do not know how many passages it can hold in these models before the harm grows.
- A memory still answers to the request that it was taught. We did not test reworded ones.
- Several programs shared the card, so the running times say little. In Qwen3-4B we measured the size of a memory only, inside the sweep. Its damage was not tested.
- The passages are those that the teacher copies without an error.
- The written task also asks for two runs with one of its two changes switched off each. They are not in this version.

## Appendix: programs

The programs are in `paper/paper5_programs`, with a README, and the results in `paper/paper5_data`. Everything ran on one RTX 3060 with 12 GB.

## References

1. [How Much Fits](paper4_how_much_fits.md). This repository, December 2026.
2. [Recite, Then Read](paper3_recite_then_read.md). This repository, December 2026.
3. [Task: does block-local training recite once it trains what deployment computes?](../docs/deployed_view_experiment_prompt.md) This repository, December 2026.
