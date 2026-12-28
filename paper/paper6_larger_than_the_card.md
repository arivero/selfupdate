# Larger Than the Card: Teaching 14 and 30 Billion Parameters with 12 GB

**The Pierre Menard Program, paper 6 · 27 December 2026 · DRAFT: some runs are still going, and the text will change**

*Program and method: Alejandro Rivero. Experiments and text: Claude Opus 5.6 (Anthropic). Repository `arivero/selfupdate`. Continues [paper 5](paper5_room_after_all.md).*

## Abstract

A graphics card with 12 GB runs a language model of about 14 billion parameters if its weights are rounded to 4 bits. Tuning such a model in full resolution takes 33 GB with the usual methods. We teach a model one block at a time. The teacher is the same model with the text in its prompt. Each block learns alone to put out the teacher's states, in full resolution, and is on the card only while it learns. It is rounded before the next one learns, so later blocks repair what the rounding of earlier ones has done. An RTX 3060 taught all 40 blocks of Qwen3-14B in this way. From its 4-bit weights the model recites all 32 taught passages word for word, and its benchmark is 69.0 (69.3 before). Qwen3-30B-A3B, 61 GB of weights, learned them in all its 48 blocks in two hours, with 8.4 GB of the card. A text that is taught with one fixed request comes back with this request only. Taught in eight varied settings each, with the same work, the passages come back in settings that the model never saw, 28 to 32 of the 32 in Qwen3-1.7B. A system prompt can be written into the weights as well. Qwen3-1.7B then follows it on new topics 95% of the time, as often as with the prompt in front. Facts from a conversation go in without training, with one equation for each half of every block. Qwen3-14B learned 24 facts on top of its lesson. It answers 64 of 72 new questions about them, still gives all its 132 common answers, and still recites all 32 passages. Qwen3-4B was told whole passages in this way and then answers 72 of the 118 questions of SQuAD for which it had needed them in the prompt.

## 1. Two walls

The memory of a graphics card sets two limits. The first is what it can run. With weights rounded to 4 bits, 12 GB hold about 14 billion parameters and the working memory of a conversation. The second is what it can tune. The usual methods keep the whole model on the card, together with everything that the way back through all layers needs. Unsloth, a widely used library for tuning on small cards, gives 33 GB as the least for a model of 14 billion parameters in 16 bits, and 8.5 GB if its weights are rounded to 4 bits and only small adapters are trained on top [1]. For Qwen3-30B-A3B, a model with experts, it gives 63 GB and 17.5 GB, and it advises against the 4-bit way for such models [2, 3].

There is a way around the second wall. Systems such as LoHan [4] and SlideFormer [5] keep the model in main memory or on fast disks and move every layer to the card and back at every training step. KTransformers [6] leaves the experts of a model in main memory and computes them on the processor. LoHan tuned all weights of a model with 175 billion parameters on a card with 16 GB. The machine had 256 GB of main memory. SlideFormer needs 128 GB for a model of 8 billion parameters. For DeepSeek-V2-Lite, 14 billion parameters with experts, the guide of KTransformers names 5.5 GB on the card and 30 GB of main memory. None of these reports names a card with 12 GB or less.

Our machine has 12 GB on the card and 30 GB of main memory. The method of papers 3 to 5 suits it, because it never needs two blocks at once, and a block visits the card once for the whole lesson instead of twice for every step. Here we take it to models that fit on the card only when they are rounded, and to one that does not fit at all.

![Card memory for tuning three models](figs/paper6_fig1.png)

**Figure 1.** Card memory for tuning with adapters. With the whole model on the card: the least amounts in Unsloth's documentation [1, 2, 3], in 16 bits and with weights rounded to 4 bits. One block at a time: measured here. The systems of [4, 5, 6] also need less on the card, and 30 to 256 GB of main memory.

## 2. The sweep

**The law** is that of the earlier papers. The teacher is the model with the text in its prompt, the student is the same model without it. For every block and every token that the student sees, the student's state after the block should equal the teacher's. No gradient passes from one block to another, and no logit enters.

**The sweep** goes from the first block to the last. A block is read from the disk. The teacher's states climb through it, and so do those of the ordinary text, on which the model shall stay as it is. Then adapters of rank 64 on all seven matrices learn for 800 steps with Adam, on the states that the taught blocks below really produce. The taught student climbs through the block, and the block leaves the card. All states wait in main memory. For Qwen3-14B they take 12 GB there.

**Steps and rate.** How much a block learns depends on the distance that its adapters can go: the number of steps times the learning rate (Figure 2). Adam makes every step about as long as the rate says, however many texts stand behind it. With the same work and the same distance, steps of 4, 8, 16 and 32 passages end close together. This is the linear scaling rule, known for plain gradient descent [10]. For Adam a square root has been derived, for gradients dominated by the chance choice of the texts [11]. Here even a step of 4 passages holds an eighth of the lesson. Our usual rate of 0.001 was too low for short trainings. With 400 steps SmolLM2-135M recites 20 to 23 of the 32 passages at this rate, 31 at 0.002 and all 32 at 0.004. At 0.008 half the steps are enough for all 32. The large models of this paper had 800 steps at 0.001.

![Error left and movement of ordinary text against steps times learning rate](figs/steps_and_rates.png)

**Figure 2.** SmolLM2-135M learns 32 passages: 50 lessons in 27 settings. Each step holds half as many pieces of ordinary text as passages. The lines join the means at each distance. The rate rises for 30 steps and then falls evenly to 5%, so the real distance is about half of the product.

**Ordinary text** is half chats and half English prose, 384 pieces of 128 tokens; for the larger models a third is added from *Don Quijote*. Beside it stand 600 requests that resemble the taught ones, with the untouched model's own answers. Taught texts, ordinary text and similar requests have the same weight.

**The texts** are 32 passages from SQuAD, 2,915 tokens, each with a request such as *Repeat the text that begins with "Luther and his colleagues introduced" word for word.* Except in Table 5, every passage was taught with this one request.

**The damage test** asks what the model still does: known facts, questions on a passage in the prompt, sentences to copy, the next words of unseen prose, and a benchmark of 300 multiple-choice questions. An answer counts as kept only if it comes out word for word as before, so this count also falls when a model changes its style and still knows the answer. Two fifths of the passages in this test also stand in the chats. Version 2 of the test counts them apart (paper 5, Section 2).

The program is written in C and CUDA, about 5,000 lines, and needs no other library than NVIDIA's matrix products. A second version in Fortran gives the same numbers up to rounding.

## 3. Thirty billion parameters

Qwen3-30B-A3B has 48 blocks with 128 small MLPs each, the experts. A router picks 8 of them for every token. Its weights take 61 GB in 16 bits. Every expert gets adapters of rank 8, the attention rank 64. All 48 blocks were taught, each with its own loss, and each passage in eight settings (Section 4). The lesson took 1 hour and 55 minutes and 8.4 GB of the card, a seventh of what the weights take. A first lesson had left out the lower 24 blocks. That halves the work and asks much of the first taught block, which has to make up for all that the ones below left out: its error fell from 0.85 to 0.09, while the later ones started at 0.10 or less.

**Table 1.** Two models taught in full resolution on one RTX 3060, none of them rounded. Facts in the same words: right answers that come out word for word as before.

| Model and blocks taught | Weights | Card memory for the lesson | Time | Passages recited | Facts in the same words | Benchmark (untouched) |
|---|---|---|---|---|---|---|
| Qwen3-1.7B, 15 to 28 | 4.1 GB | 1.8 GB | 50 min | 32 of 32 | | 52.3 (52.3) |
| Qwen3-30B-A3B, 25 to 48 | 61 GB | 5.7 GB | 92 min | 32 of 32 | 45 of 47 | 63.3 (63.7) |
| **Qwen3-30B-A3B, all 48** | 61 GB | 8.4 GB | 115 min | **32 of 32** | 44 of 47 | 62.7 (63.3) |

After the lesson for all blocks the large model copies all 117 sentences and gives 26 of its 30 answers about a passage in the same words. In unseen English prose 91% of its most likely next words stay the same, in Spanish 93%. (After the first lesson it had been 65% in Spanish, because its ordinary text was English only.) In settings that it was never taught it recites 28 of the 32 passages with another system prompt, 30 after a greeting and 30 with the request in other words, but only 6 after another question. There 21 of the others have one to three wrong words among about 90, and 5 have more.

The time follows from a simple count. Every training step takes each token forward and back through the parameters that work on it, four operations for each parameter and token. An RTX 3060 delivers about 40% of its peak in this program. For models with experts the time doubles, because many small products use the card badly. The formula gave 156 seconds for a block of Qwen3-30B-A3B, and the measured time was 158. The lesson for all blocks, with the faster step that is described below, takes 144.

The two older runs multiplied in TF32, where the card rounds the factors to 10 binary digits. Later a recording of single training steps showed how the card spends its time. The products with the block's own weights keep its arithmetic units busy, and everything else waits for the card's memory. With factors in bfloat16 (7 digits, the form in which the models are published) this rest is two thirds of a step. A second version of the step makes fewer journeys to the memory: what the training never changes is computed once for each text, the adapters travel inside the large products, and loops over the same numbers became one loop. For Qwen3-1.7B a step now takes 29 milliseconds in bfloat16 where it took 43, and 60 in 32 bits where it took 97. The lesson does not suffer. With three seeds SmolLM2 recites 21, 23 and 20 of 32 passages as before. Written in Fortran, the step takes the same time within 3%. In JAX, whose compiler arranges the work itself, it takes between 5% less and 22% more.

## 4. In full, then in 4 bits

A model that runs on this card only in 4 bits should still learn in full resolution. The simplest plan is to teach it as above and to round it at the end. That destroys the lesson. SmolLM2-135M recites 19 to 21 of 32 passages after 400 steps per block, and none after rounding.

So the rounding becomes a part of the sweep. A block learns in full resolution, its adapters are merged into its weights, the weights are rounded, and the student's states climb through the rounded block. The next block then learns on what the rounded one really puts out, and repairs its errors together with its own lesson. We keep to the form Q4_0 of the program llama.cpp: 32 neighbouring weights share a scale in 16 bits, and each weight keeps 4 bits.

**Table 2.** SmolLM2-135M, 32 passages, 400 steps per block.

| Rounding | Passages recited | Tokens right | Benchmark (untouched 41.0) |
|---|---|---|---|
| none | 19 and 21 (two runs) | 99.4% | 38.7 |
| at the end | 0 | 81.1% | |
| inside the sweep: scales chosen by use | 8 | 98.3% | 36.3 |
| ... with error feedback | 16 | 99.1% | 38.0 |
| ... and a last fit | **27** (and 27, 27, 27 with bfloat16 products and three seeds) | 99.8% | 41.0 |

*Scales chosen by use.* The rule of Q4_0 takes the scale from the farthest of the 32 weights. We try 19 scales near it and count each error by how strongly its input column is used.

*Error feedback.* The weights are rounded column by column, and every column takes over what the ones before it got wrong in the products with the inputs. The method is known as GPTQ [7]. It needs the sum of the inputs' products over the ordinary text and the lesson, and its Cholesky factor.

*A last fit.* Six of the seven matrices are rounded first. What the block's output lacks now is a linear problem for the last matrix, the one that writes the MLP's output. One ridge equation solves it, for the lesson and the ordinary text together, and then the last matrix is rounded with error feedback. So a block repairs itself before the next one has to.

**With a higher rate the lesson is complete,** rounded or not. Table 3 compares the usual setting with 800 steps of 8 passages at the rate 0.004, which is the same work. All three seeds then recite the 32 passages from 4 bits, as they also do with 200 steps of 16 passages at 0.008. The model then gives more of its facts in the same words and copies better. Its benchmark is 1 to 2 points lower, as much as two equivalent roundings differ.

**Table 3.** SmolLM2-135M, 32 passages, both lessons with the same work. Rounding: inside the sweep, with a last fit. The untouched model has a benchmark of 40.3 here. "Kept" counts right answers that come out word for word as before.

| Rate | Weights | Passages recited | Facts in the same words, of 102 | Sentences copied, of 35 | Shift in unseen prose | Benchmark |
|---|---|---|---|---|---|---|
| 0.001 | in full | 21 | 38 | 6 | 0.089 | 38.7 |
| 0.004 | in full | **32** | 50 | 25 | 0.087 | 37.3 |
| 0.001 | 4 bits | 27 | 42 | 13 | 0.197 | 38.7 |
| 0.004 | 4 bits | **32** | 46 | 23 | 0.175 | 36.3 |

The last fit is also the most reliable of the four rules. When the same adapters are merged and rounded a second time, tiny differences in the sums lead to other roundings. With error feedback alone the lesson then falls from 16 passages to 5, because the later blocks had learned to repair the errors of the first rounding. With the last fit it stays at 26.

What does rounding cost a model that has learned nothing? In unseen prose the divergence of SmolLM2's predictions is 0.263 with the rule of Q4_0, 0.162 with the scales chosen by use, 0.122 with error feedback, and 0.082 with the last fit.

**How far to trust the fit.** Large models have more unknowns for each token of ordinary text: Qwen3-14B has about 8 tokens for each of its 17,408 units, SmolLM2 had 32. With 8 tokens for each unit a weakly held fit costs SmolLM2 0.105, a strongly held one 0.078. The large models get the strong one, a ridge of 0.3 times the inputs' mean square.

**The first word.** In a lesson for all 36 blocks of Qwen3-4B, ordinary text suddenly moved two to three times as far in the blocks 8 to 10. The rounding did it, and it did it to one word. From block 8 on the state of the first word of any text is about 250 times as large as the others. Such giants are known from many models [16], and so is the attention that the first word draws [17]: here it is read as much as 72 other words together. Q, K and V see 93% of it in a single place, where their weights are small. In 4 bits its key was wrong by 42% and its value by 123%, against 3% and 5% for the other words. With K rounded for the first word only, ordinary text moved by 19.0 thousandths in this block, with K rounded for all the others by 8.2, and without any rounding by 8.1.

Our sums for the error feedback had let each word count by one over the square of its size, which is right for its own state. The key and the value of a word are read by others. Now a word counts for Q, K and V by its own importance and by how much it is read, which is the sum of the squared attention that it receives. And the groups of 32 columns with the largest inputs are rounded first, so that all the others can make up for their errors. Both ideas were known: IntactKV [12] describes the harm to these words and keeps their keys and values from the full model, RSQ [13] and BoA [14] use the attention in the sums, and Gafni et al. [15] order the groups. Together they leave an error of 0.8% in the first word's key and 4.2% in its value, less than the other words have, and those improve as well. Rounding alone then moves the predictions of an untaught Qwen3-0.6B in unseen English by 0.058 instead of 0.085, in Spanish by 0.052 instead of 0.078. The lesson of Qwen3-4B, rounded again in this way, does a quarter less harm (0.129 instead of 0.167), and the file has the same form and size.

**Table 4.** Models taught in full resolution and rounded to 4 bits inside the sweep.

| Model | Blocks trained, 800 steps each | Rule | File | Card memory taken | Passages recited | Benchmark: taught and rounded / only rounded / untouched |
|---|---|---|---|---|---|---|
| Qwen3-8B | 19 to 36, and 200 steps of repair below | scales | 3.9 GB | 3.8 GB | 29 of 32 (99.86% of the tokens) | 60.0 / not yet measured / 63.0 |
| Qwen3-8B | all 36 | last fit | 3.9 GB | 9.3 GB | 31 of 32 (99.97%) | 60.0 / not yet measured / 63.0 |
| Qwen3-14B | 21 to 40 | last fit | 7.4 GB | 8.0 GB | 32 of 32 | 68.7 / not yet measured / 69.3 |
| **Qwen3-14B** | **all 40** | last fit, first word repaired | 7.4 GB | 11.2 GB | **32 of 32** (100%) | 69.0 / not yet measured / 69.3 |

The later program takes more of the card than it needs. It keeps products there that would otherwise be computed again in every step, as far as there is room. How small the card may be is being measured.

**Fourteen billion parameters.** Qwen3-14B has 29.5 GB of weights in 16 bits, more than twice what the card holds. In 4 bits it runs on the card, and it is about the largest dense model that does. All of its 40 blocks were trained in full resolution, and each was rounded before the next one learned. The result is one file of 7.4 GB without any adapter beside it. Given nothing but the 32 requests, it writes all 32 passages without an error. It still has nearly all that the untouched model has, which runs in 16 bits: 46 of 48 known facts, 27 of 31 answers about a passage in the prompt and all 116 copied sentences come out word for word as before. In unseen English prose 89% of its most likely next words are the same, in Spanish 90%. These differences hold the cost of the teaching and of the rounding together. The lesson took three hours.

A lesson of the day before had trained the upper 20 blocks only. The lower 20 had learned from the last fit alone: it aims at the teacher's states in every block, so each of them got one equation for the passages and the ordinary text. That lesson recites all 32 passages, too. In the lower half the new one leaves half the error in the passages and moves ordinary text half as far (behind block 10 by 0.0027 instead of 0.0052). The upper blocks even most of this out. Behind the last one the error is 0.0255 against 0.0260, and ordinary text has moved by 0.0052 against 0.0060. Part of the gain comes from the first word, which is rounded better now.

Tuning on weights that are already rounded would also fit on this card (Figure 1). It trains adapters on top of a 4-bit model. Here every block learns with its full weights and the rounding comes afterwards, so nothing has to stay in 16 bits beside the packed model.

**Where the lesson lands.** All blocks learn with the same number of steps, but they do not change by the same amount (Figure 3). In the small models the upper third of the blocks changes about twice as much as the lower one. In Qwen3-4B and 8B the load is spread evenly, and in the 14B the lower third carries the most, 56% of the whole change in squares. The settings of the lessons were the same for all six models, and in Qwen3-0.6B none of them explains the slope. The large models also have more blocks, 36 and 40 instead of 28 and 30, so size and depth cannot be told apart here. In fine-tuning with one loss at the output the states change more towards the output, at all sizes from 0.1 to 7 billion parameters [31]. For the weights this has been shown for OLMo2-13B [33].

![Change of every block in five models](figs/depth.png)

**Figure 3.** The relative change of every block after the same lesson of 32 passages, one run for each model.

**A lesson for every setting.** So far a passage had one request, always with the same system prompt. Asked in any other way, the lesson is gone. With another system prompt, after "Good morning!", after another question or with the request in other words, Qwen3-14B and Qwen3-4B recite none of their 32 passages. They copy the first words from the request and invent the rest, as if they had never been taught. The request works like a password.

Variety is the cure, and it takes no more work. We taught each passage in eight settings, random combinations from a pool of 17 system prompts, 14 openings, 12 earlier questions with answers, and 11 wordings of the request. The number of steps stayed the same. The settings of the test come from outside the pool (Table 5). Qwen3-0.6B now recites 13 to 19 passages in settings that it never saw, and Qwen3-1.7B 28 to 32, with less harm to other text than in its earlier lessons. Eight settings that are the same for all passages do not reach that.

**Table 5.** Passages recited word for word, of 32, in the setting of the lesson and in four settings that were in no lesson. All blocks taught, 800 steps, weights in 16 bits. (By a mistake one request was cut in the lessons from the pool. The one passage that Qwen3-1.7B misses in the first column is this one.)

| Model and lesson | As in the lesson | Another system prompt | After a greeting | After another question | Request in other words | Benchmark (untouched) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, one request | 26 | 0 | 0 | 0 | 0 | 44.7 (44.7) |
| Qwen3-0.6B, 8 settings, the same for all | 22 | 8 | 11 | 0 | 0 | 43.7 (45.0) |
| Qwen3-0.6B, 8 for each from the pool | 19 | **19** | **17** | **13** | **13** | 47.3 (44.7) |
| **Qwen3-1.7B, 8 for each from the pool** | **31** | **30** | **32** | **28** | **29** | 52.0 (52.3) |
| **Qwen3-30B-A3B, 8 for each from the pool** | **32** | **28** | **30** | 6 | **30** | 62.7 (63.3) |

That facts must be varied in training before a model can give them in another form is known [36], and model editing puts random words in front of a fact while it computes the change [37]. What was trained in from a text stays bound to the words in front of it and comes back when these are put back [44]. For whole texts that are recited under system prompts which were never taught we found no earlier report. In another study a text that was repeated 128 times behind 4,000 changing words could not be recited at all [38]. No request named it there.

In the last block of Qwen3-8B the training ran away at first, and nothing could be recited. The program now compares the loss before and after each block. If a block got worse, it is taught again with a third of the learning rate. The second attempt succeeded.

## 5. The same fit without rounding

If the fit repairs a rounded block so well, what does it do for one that is not rounded? The correction it asks for has the full rank of the matrix. We keep its best map of rank 256, which joins the adapter. SmolLM2 recites 28 of 32 passages with it after 400 steps, against 19 and 21 without it. The harm in unseen prose rises a little, from 0.089 to 0.102. The fit does not replace the training: after 200 steps it brings the lesson to 4 passages, after 100 steps to none.

## 6. A system prompt in the weights

A system prompt is a text, too, and one that is in front of every conversation. We took three rules that are easy to check: "Always answer in Spanish. Use at most two sentences. End every answer with the word Vale." Qwen3-1.7B wrote 540 requests on 48 topics itself and answered them with the prompt in front. The teacher has the prompt, the student has none, and all 28 blocks learned for 600 steps each. The test has 110 requests on 12 other topics.

**Table 6.** Requests on topics that were never taught.

| Qwen3-1.7B | In Spanish | At most two sentences | Ends with "Vale" | All three |
|---|---|---|---|---|
| untouched | 0% | 15% | 0% | 0% |
| prompt in front | 95% | 99% | 100% | 95% |
| **prompt in the weights** | **95%** | **99%** | **100%** | **95%** |

Whether the answers are also as useful has not been judged yet. In prose 97% of the next words stay the same, and the benchmark is at 51.0 (52.3 untouched).

**Where it lands.** The prompt changed the lower, middle and upper third of the blocks by 38%, 25% and 36% of the whole change, and three quarters of the change are in the attention. Chapter IX of *Don Quijote* went elsewhere in the same model: 72% into the upper third, and three quarters into the MLPs. A rule seems to change how the model attends, a text what its MLPs hold. These are sizes of weight changes. Whether the parts with large changes also carry the behaviour has to be tested by taking them away.

## 7. Modules

A memory can also stay beside the rounded weights in full resolution. Then the same 4-bit model serves with one memory, with another, or with none. `sweep --module` teaches a memory for weights that are already rounded, and `say --module` plugs it in. In a small test SmolLM2 recited 6 of 6 texts with its module, and none when the same memory was merged and rounded with the weights. `say` takes several modules at the same time. Whether they disturb each other is the next test.

## 8. Told in a conversation

The lesson of Qwen3-14B took three hours. What comes up in a conversation has to go in faster, and the lesson must survive it. `say --learn` writes facts into the weights with equations alone, by the same law as the sweep: every block has its own target inside the block, and no loss on words enters.

**One equation for each half of a block.** When the model is told a fact, it writes about a dozen questions on it and answers them with the fact in its prompt. This run is the teacher. The student reads the same questions and answers without the fact. From the first block to the last, each half of a block gets one ridge equation for the matrix that writes its output, first the attention, then the MLP. The equation brings the student to the teacher's state behind this half, and it holds the matrix still in the directions that ordinary text uses. Mazzawi et al. also take targets from the prompted model in every layer, the outputs of the attention, and write them into the MLPs [29]. In Qwen3-4B the attention alone learns nearly as much as the MLP and costs nothing: 55 of 72 answers against 59, with 131 and 123 of 131 common questions left. Both together, with less weight for the facts, give 59 and 127.

Facts told one after the other wear each other down, because each new one shifts the states on which the earlier ones rest. So the model takes a *nap* now and then: it solves for all facts together, from the untouched weights. The word is borrowed from people, whose memory gains a little from a nap in the afternoon [30]. In the theory of a quick and a slow memory the slow one learns gradually, by replay [32]; our model starts again from its untouched weights. Model editing calls the operation batch editing [24], and Baranov, who repairs facts written into the weights, speaks of sleep [22].

**Small enough.** The matrices that hold ordinary text still would take 63 GB for Qwen3-14B. The program keeps them only in the 1,024 directions that ordinary text uses most, with the mean for all others, and gives each change a rank of 128. This fits on the card beside the packed weights.

**The lesson stays.** The first 14B that was told facts had lost its lesson and recited none of the 32 passages. Protecting them like ordinary text does not help enough. With a hundred times the weight Qwen3-4B still recites 6 of 32, because what is left of the change in one block shifts what the next one gets. The cure is a condition: the change of every matrix is exactly zero on the words of the lesson. Then the first block gives for them what it gave before, the second one gets what it got before, and nothing shifts in any block, whatever the model is told. For networks that learn one task after another this has been proved, and used with directions that are nearly free [23]. Each word that is kept takes one of the directions that enter a matrix. The lesson needs 3,566 of them. The MLP of Qwen3-14B has 17,408 and its attention 5,120.

**Table 7.** Models in 4 bits that were taught 32 passages and then learned 24 invented facts in one nap. The 72 questions ask for the facts in other words, and 132 common questions show the harm. Nothing is in the prompt. One run for each line.

| Model | Lesson | Passages recited, before and after | Questions about the facts, before and after | Common questions, before and after |
|---|---|---|---|---|
| Qwen3-4B | not kept | 32, 0 | 1, 59 | 131, 127 |
| Qwen3-4B | kept | 32, **32** | 1, 52 | 131, 126 |
| Qwen3-14B | not kept, attention only | 32, 0 | 0, 60 | 132, 132 |
| Qwen3-14B | kept | 32, **32** | 0, 58 | 132, 132 |
| **Qwen3-14B, three times the weight for the facts** | **kept** | 32, **32** | 0, **64** | 132, **132** |

Before, Qwen3-14B took one Marta Olivares for a painter from Cádiz. Now it says that she repairs violins in Cuenca, as it was told. The 32 passages come out letter for letter as before. The nap took seven minutes with both halves and the lesson kept, and three and a half with the attention alone and nothing kept. The settings were chosen with these 24 facts. *Table 10 will show four models that are told a second set of 24 facts, one after the other. Nobody has looked at these facts. They are being measured.*

**In other settings.** All these questions were put in a new conversation with the usual system prompt. Table 8 puts them in three other settings, and asks for the passages of the slow lesson in the same way. The facts come back nearly as often. The passages do not come back at all: the model copies the first words from the request and then invents, as if it had never had the lesson. A fact was practised with a dozen questions, a passage of this lesson with one fixed request (Section 4).

**Table 8.** Qwen3-14B with its lesson and 24 told facts, at the smaller weight.

| Asked | Facts, of 72 questions | Passages, of 32 |
|---|---|---|
| as in the tests above | 58 | 32 |
| with another system prompt | 55 | 0 |
| after a greeting | 59 | 0 |
| after another question and its answer | 54 | 0 |

**Knowing a text.** A model that recites a text does not yet know it. Of SQuAD's 183 questions about the 32 passages, Qwen3-14B needs the passage in its prompt for 124, and after a recitation lesson in the upper half of its blocks it answered 16 of these. So we told Qwen3-4B the 32 passages, one after the other, as if they were facts. It wrote 443 questions about them, and each passage took about 40 seconds. Then came SQuAD's own questions, with nothing in the prompt (Table 9). The model answers 72 of the 118 questions for which it needs the passage, and it has lost none of the 20 that it could answer before. Nine of the 118 nearly repeat one of its own questions; without them it is right in 64 of 109.

**Table 9.** SQuAD's questions to Qwen3-4B in 4 bits, before and after it was told the 32 passages.

| | All 183 questions | The 118 that need the passage | Common questions, of 132 |
|---|---|---|---|
| before | 20 | 0 | 131 |
| passage in the prompt | 138 | 118 | |
| **told, nothing in the prompt** | **96** | **72** | 128 |

This closes 64% of the gap between a model without the text and one with it in the prompt, a measure that others use as well [42, 43]. By training others reach more. Own questions that are answered under the text close nearly the whole gap, for about 200 documents in 24 hours on one large card [40]. SEAL raises a model of 7 billion parameters from 33 to 47% of SQuAD's questions for one passage and to 58% for 200 at once, and there passages learned one after the other wear each other down [39]. By formula, AnyEdit writes whole texts one at a time, towards targets that gradient descent has found [41].

**Repeating does not help.** Would a slow lesson fix the facts better? Qwen3-1.7B, told the 24 facts one after the other, with naps, gave 52 of 72 answers and kept 127 of 129 common ones. Then the sweep taught the questions and answers of its own diary to all 28 blocks, 83 passes in 22 minutes, and the quick memory was dropped. The model gave 48 answers and kept 128 common ones, with the same mix-ups. One solution does as well as 83 repetitions of the same practice. The slow lesson is still useful: it leaves a plain 4-bit file and an empty quick memory.

**What it gets wrong.** The mistakes are mix-ups between facts that resemble each other. The 14B knows both ferries, and gives the Grey Falcon the hour of the Blue Heron. That edits of similar subjects disturb each other is known [27]. We asked Qwen3-4B its own practice questions about such pairs. If the question does not contain the answer, it names the right hour, year, height or town in 46 of 65, and in 59 with the fact in its prompt. So part of the loss is there before a question is put in new words. More weight for the facts brings more of them back. In Qwen3-4B that costs common knowledge (112 instead of 125 of 131 common answers with three times the weight and the lesson kept), in the 14B it costs none (Table 7). Models that were trained on "A is B" often cannot say who is B [28]. Questions that start from the far end of a fact are hard for our small models, too: Qwen3-0.6B and 1.7B answer 4 of 11, the 14B 10 of 11.

## 9. Known and new

*Known:*

- **Teaching a model what its prompt would tell it,** by matching hidden states and output probabilities, with all layers trained together [8].
- **Models larger than the card:** moving their layers at every step [4, 5], or computing the experts on the processor [6].
- **Rounding:** the 4-bit form and its rule; error feedback, GPTQ [7]; training with rounding block by block, and then the step sizes through the whole model, to keep a model as it was [9]; the giant first word [16], the attention that it draws [17] and what rounding does to it [12]; sums in which a word counts by the attention it receives [13], or with the whole matrix of the attention in them [14]; rounding the groups of columns with the largest inputs first [15].
- **Rates:** exchanging the size of a step for the learning rate [10].
- **Settings:** facts must be varied in training before they come in another form [36], a text stays bound to the words in front of it [44], and random words are put in front of a fact while it is edited [37].
- **Facts by formula:** least squares in MLP matrices [19], one fact after the other [20] or all together [24], and away from directions that other knowledge uses [21]. The model's own prompted states as targets in every layer, written into the MLPs, for instructions and for up to 32 invented facts in a model of one billion parameters [29]. The content of an instruction in closed form [35].
- **Facts from a conversation:** what its user says, written into a model on a phone, with a formula of rank one as the last step [34]; invented facts, with a sleep that repairs them, ten of them in a model of 70 billion parameters in 4 bits on two large cards [22].
- **Knowing a text without having it in the prompt:** by training on the model's own questions or statements about it [39, 40, 42, 43]; whole texts by formula, one at a time [41].
- **Keeping:** a change that is zero on earlier inputs in every layer [23], and texts to be kept as rows of such an equation [26]. That edits in lower layers shift what the upper ones see [24, 25].

*New, as far as we know:*

- Writing a text into a model of 30 billion parameters with one block on the card at a time and no gradient between blocks.
- Teaching and rounding in one pass over the blocks, where the rounded block is what the next one learns on, and a fit of the last matrix that serves the lesson and the rounding together.
- A system prompt written into the weights in this way.
- Whole texts taught in varied settings, so that they come back under system prompts and requests that were never taught.
- Facts written in closed form into both halves of all blocks, with the model's own prompted states as the targets, while a lesson of whole texts stays word for word, in 4 bits on a card with 12 GB.
- Whole passages written in by formula with the model's own questions, one after the other, so that it answers other people's questions about them.

## 10. Limits

- One lesson of 32 passages, and one run for each large model.
- The earlier lesson of Qwen3-14B was stopped once by lack of room on the card, after block 32, and went on from its saved blocks. Its blocks 21 to 32 were taught with TF32 products, blocks 33 to 40 with bfloat16.
- The benchmark has 300 questions. Two equivalent roundings of SmolLM2 differed by 2 points.
- The method as we understand it teaches all blocks, each a little. Two lines of Table 1 and two of Table 4 are older lessons for a part of the blocks. They are kept for comparison.
- Steps and rates were explored in full with the smallest model only. In two blocks of Qwen3-8B the rate 0.001 was the best of three, and a study of nine models from 0.6 to 32 billion parameters finds the same best rate for all of them [18].
- A lesson of recitation does not make a model know the text. The Qwen3-14B that was taught in its upper 20 blocks answers 16 of 124 questions directly. If it first recites the passage and is asked in the same conversation, it answers 73; the untouched one has 108 with the true passage in the same place. Both abilities in one model, reciting and knowing, are the next test.
- The large lessons of this paper were taught with one request for each passage, and they come back with this request only (Section 4). The cure was tested in the two smallest Qwen3 models and in Qwen3-30B-A3B, which is still weak after another question. A lesson from the pool for the two large dense models follows.
- Ordinary requests were protected, and the damage was measured, under the usual system prompt only. What the lessons from the pool do to ordinary requests in the other settings is being measured.
- A kept lesson is safe only if it is asked for in the same words from the first one on. The facts of Section 8 are invented, in English, and few. Every kept word uses up a direction, so this way of keeping is for lessons and not for libraries.
- The usual methods were not run for comparison. Their needs are quoted from their documentation.
- Speed in 4 bits was not our aim. Qwen3-14B writes the 32 passages, 2,915 tokens, in 86 seconds, four at a time and with the loading of the file included.

## References

1. Unsloth documentation: *Fine-tuning requirements*. https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md
2. Unsloth documentation: *Faster MoE*. https://unsloth.ai/docs/basics/faster-moe.md
3. Unsloth documentation: *Qwen3, how to run and fine-tune*. https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune
4. C. Liao et al. LoHan: Low-Cost High-Performance Framework to Fine-Tune 100B Model on a Consumer GPU. arXiv:2403.06504, version 2. Published as *Ratel*, ICDE 2025.
5. R. Yang, Z. Wen. An Efficient Heterogeneous Co-Design for Fine-Tuning on a Single GPU (SlideFormer). DAC 2026. arXiv:2603.16428.
6. P. Li et al. KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning. 2026. arXiv:2612.13730, and https://github.com/kvcache-ai/ktransformers
7. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023. arXiv:2210.17323.
8. L. Caccia et al. *Training Plug-and-Play Knowledge Modules with Deep Context Distillation*. COLM 2025. arXiv:2503.08727.
9. M. Chen et al. EfficientQAT: Efficient Quantization-Aware Training for Large Language Models. ACL 2025. arXiv:2407.11062.
10. P. Goyal et al. Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour. 2017. arXiv:1706.02677.
11. S. Malladi, K. Lyu, A. Panigrahi, S. Arora. On the SDEs and Scaling Rules for Adaptive Gradient Algorithms. NeurIPS 2022. arXiv:2205.10287.
12. R. Liu, H. Bai, H. Lin, Y. Li, H. Gao, Z. Xu, L. Hou, J. Yao, C. Yuan. IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact. Findings of ACL 2024. arXiv:2403.01241.
13. Y.-L. Sung, P. Yadav, J. Li, J. Yoon, M. Bansal. RSQ: Learning from Important Tokens Leads to Better Quantized LLMs. 2025. arXiv:2503.01820.
14. J. Kim, H. Kim, E. Cho, C. Lee, J. Kim, Y. Jeon. BoA: Attention-aware Post-training Quantization without Backpropagation. ICML 2025. arXiv:2406.13474.
15. T. Gafni, A. Karnieli, Y. Hanani. Dual Precision Quantization for Efficient and Accurate Deep Neural Networks Inference. CVPR workshops 2025. arXiv:2505.14638.
16. M. Sun, X. Chen, J. Z. Kolter, Z. Liu. Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762.
17. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. Efficient Streaming Language Models with Attention Sinks. ICLR 2024. arXiv:2309.17453.
18. C. O'Neill, M. Jayasekara, H. Partridge. Post-Training Science for Supervised Fine-Tuning. 2026. arXiv:2609.01244.
19. K. Meng, A. S. Sharma, A. Andonian, Y. Belinkov, D. Bau. Mass-Editing Memory in a Transformer. ICLR 2023. arXiv:2210.07229.
20. X. Wang, S. Lyu, Y. Gu, J. Huang, P. Lu, Y. Cui, X.-W. Chang. Beyond Hard Writes and Rigid Preservation: Soft Recursive Least-Squares for Lifelong LLM Editing. IJCAI 2026. arXiv:2601.15686.
21. J. Fang, H. Jiang, K. Wang, Y. Ma, J. Shi, X. Wang, X. He, T.-S. Chua. AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models. ICLR 2025. arXiv:2410.02355.
22. V. Baranov. Sleep-Wake Memory Convergence in Weight-Edited Language Models. Preprint, 2026. https://doi.org/10.5281/zenodo.18778768
23. S. Wang, X. Li, J. Sun, Z. Xu. Training Networks in Null Space of Feature Covariance for Continual Learning. CVPR 2021. arXiv:2103.07113.
24. B. Liu, W. Liu, Z. Deng, J. Wang, Y. Li, R. Li. Rethinking Sequential Locate-Then-Edit: Optimality and Stability. NeurIPS 2026. arXiv:2611.33692.
25. S. Sugawara, Y. Okada. FedAlphaEdit: Null-Space-Aligned Merging for Collaborative Knowledge Editing. 2026. arXiv:2610.11033.
26. M. Schröder. Calibrated Closed-Form Direct Knowledge Editing in Language Models. 2026. arXiv:2612.06650.
27. C. Hu, P. Cao, Y. Chen, K. Liu, J. Zhao. Knowledge in Superposition: Unveiling the Failures of Lifelong Knowledge Editing for Large Language Models. AAAI 2025. arXiv:2408.07413.
28. L. Berglund, M. Tong, M. Kaufmann, M. Balesni, A. C. Stickland, T. Korbak, O. Evans. The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A". ICLR 2024. arXiv:2309.12288.
29. H. Mazzawi, B. Dherin, M. Munn, A. Goldwaser, M. Wunder, J. Gonzalvo. Transmuting prompts into weights. 2025. arXiv:2510.08734.
30. R. L. F. Leong, J. C. Lo, M. W. L. Chee. Systematic review and meta-analyses on the effects of afternoon napping on cognition. Sleep Medicine Reviews 65, 101666, 2022. https://doi.org/10.1016/j.smrv.2022.101666 (Read as an abstract only.)
31. J. Billa. Decomposing the Depth Profile of Fine-Tuning. 2026. arXiv:2604.17177.
32. D. Kumaran, D. Hassabis, J. L. McClelland. What Learning Systems do Intelligent Agents Need? Complementary Learning Systems Theory Updated. Trends in Cognitive Sciences 20(7), 512–534, 2016. https://doi.org/10.1016/j.tics.2016.05.004
33. Q. Zhao, X. Gong, X. Chen, Z. Kang, X. Li. A Layer-wise Analysis of Supervised Fine-Tuning. ACL 2026. arXiv:2604.11838.
34. Z. Lu, D. Xu, D. Cai, Z. Li, W. Liu, F. Liu, S. Wang, M. Xu. MobiEdit: Resource-efficient Knowledge Editing for Personalized On-device LLMs. 2025. arXiv:2506.13772.
35. F. Qi. QF: Quick Feedforward AI Model Training without Gradient Back Propagation. 2025. arXiv:2507.04300.
36. Z. Allen-Zhu, Y. Li. Physics of Language Models: Part 3.1, Knowledge Storage and Extraction. ICML 2024. arXiv:2309.14316.
37. K. Meng, D. Bau, A. Andonian, Y. Belinkov. Locating and Editing Factual Associations in GPT. NeurIPS 2022. arXiv:2202.05262.
38. Y. Xu, A.-J. Solergibert i Llaquet, A. Bosselut, I. Schlag. Positional Fragility in LLMs: How Offset Effects Reshape Our Understanding of Memorization Risks. NeurIPS 2025. arXiv:2505.13171.
39. A. Zweiger, J. Pari, H. Guo, E. Akyürek, Y. Kim, P. Agrawal. Self-Adapting Language Models. NeurIPS 2025. arXiv:2506.10943.
40. K. Kujanpää, P. Marttinen, H. Valpola, A. Ilin. Efficient Knowledge Injection in LLMs via Self-Distillation. TMLR 2025. arXiv:2412.14964.
41. H. Jiang, J. Fang, N. Zhang, G. Ma, M. Wan, X. Wang, X. He, T.-S. Chua. AnyEdit: Edit Any Knowledge Encoded in Language Models. ICML 2025. arXiv:2502.05628.
42. Z. Yang, N. Band, S. Li, E. Candès, T. Hashimoto. Synthetic continued pretraining. ICLR 2025. arXiv:2409.07431.
43. J. Zhang, F. He, X. Liang, Z. Xu, H. Xu, H. Huang, S. Wu, N. Zhang. Cortex: Consolidating Context into Parametric Memory. 2026. arXiv:2610.20399.
44. Z. Zhou, M. Zhang, S. Wu, X. Ye, C. Zhang, Z. Chen, P. Ren. Uncovering Context Reliance in Unstructured Knowledge Editing. 2026. arXiv:2602.19043.
