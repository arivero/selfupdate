# Larger Than the Card: Teaching 32 Billion Parameters with 12 GB

**The Pierre Menard Program, paper 6 · 29 December 2026 · DRAFT**

*Named after Borges's Pierre Menard, who writes the* Quixote *again, word for word. Program and method: Alejandro Rivero. Experiments and text: Claude Opus 5.6 (Anthropic). Repository `arivero/selfupdate`. Continues [paper 5](paper5_room_after_all.md).*

## Abstract

A graphics card with 12 GB runs a language model of about 14 billion parameters if its weights are rounded to 4 bits. Usual training keeps the whole model on the card. For small additions to the weights (adapters) a widely used library names 33 GB in 16 bits and 8.5 GB on rounded weights. We train one layer at a time, alone on the card. The teacher is the model with a text in its prompt. The student lacks the text. Each layer of the student learns, with unrounded weights, to reproduce the teacher's internal state after that layer. It is rounded before the next one learns, so later layers correct its rounding errors. On an RTX 3060 Qwen3-14B learned 32 new passages in all its 40 layers and writes 31 of them word for word from its 4-bit weights. A sealed exam by an outside author showed how much that depends on the way of asking: 30 passages come back after another greeting, 21 under another system prompt, and none if the request uses other words. After a lesson with far more varied requests, written by others, Qwen3-1.7B writes 152 of 160 in the new settings of a second sealed exam. Qwen3-32B exceeds the card even in 4 bits. After a lesson for all weights of its 64 layers it writes all 32 passages, and 113 of 160 in those new settings. Facts from a conversation are written in by least squares, without training: in the best of five runs Qwen3-14B then answers 64 of 72 questions about 24 invented facts, and it still recites its earlier lesson if it is asked as it was taught.

## 1. Two walls

Our aim is a model that takes what stands in its prompt into its weights, on its user's own machine: a text, a rule, a fact from a conversation. The test of this paper is strict. After a lesson the model must write a taught passage word for word, with nothing but the request in its prompt.

The memory of a graphics card sets two limits. The first is what it can run. With weights rounded to 4 bits, 12 GB hold about 14 billion parameters and the working memory of a conversation. The second is what it can train. Usual training keeps the whole model on the card, together with the intermediate results of all layers, which the computation of the gradient needs. Even if only *adapters* learn, small additions to the weight matrices, Unsloth, a widely used library for small cards, names 33 GB as the least for a model of 14 billion parameters in 16 bits, and 76 GB for 32 billion [1]. On weights that were first rounded to 4 bits it names 8.5 and 26 GB. So adapters for a rounded model of 14 billion parameters can be trained on a card with 12 GB. The rounded weights themselves do not change then, and the adapters stay beside them as a second file. For Qwen3-30B-A3B, whose layers hold 128 small networks each (*experts*), of which 8 work on any one word, the library names 63 and 17.5 GB and advises against the 4-bit way [2, 3]. (The Qwen3 models are those of [4].)

Larger models can be trained on a small card if their layers wait in main memory or on fast disks, and come to the card and leave it at every step [5, 6, 7]. LoHan fits the training of all weights of a model with 175 billion parameters on a card with 16 GB, in a machine with 256 GB of main memory [5]. For adapters very little card memory is enough. A report of December 2026 names a peak of 6.4 GB for Qwen3-14B and 7.3 GB for Qwen3-32B, both in 4 bits [8], and another one trained adapters for a model of 8 billion parameters on a laptop card with 4 GB [9]. The price is time, because every layer travels to the card twice in every step. In [8] a training run for Qwen3-14B took 5 times as long as with the whole model on the card. (We have no times for one and the same lesson with these systems and with ours.)

We train one layer at a time. The card never holds two layers together, and each layer comes to the card once in the whole run. The method needs little main memory as well; our machine has 30 GB. Each layer learns with its unrounded weights, and what it has learned is rounded into them afterwards. So a lesson in 4 bits leaves one file and nothing beside it.

![Card memory for training four models](figs/paper6_fig1.png)

**Figure 1.** Card memory for training four models. With the whole model on the card: the least amounts in Unsloth's documentation, for adapters on weights in 16 bits and in 4 bits [1, 2, 3]. With layers that come and go at every step: peaks measured in [8], for adapters on weights in 4 bits. One layer at a time: what our lessons took. Our program fills free card memory with intermediate results that it would otherwise compute again, so these bars are upper bounds.

## 2. One layer at a time

**The rule.** A language model reads a text token by token (words and pieces of words) and passes one vector for each token from layer to layer. We call the vector after a layer the *state* of the token there. A *lesson* is one training run for a set of texts. Its teacher and its student are the same model with two different prompts. Both begin with the system prompt, the standing instruction at the start of a conversation; the usual one here is "You are a helpful assistant." The teacher's prompt then holds the text, and three exchanges in which the request is answered with the text. (With these examples the model repeats nearly every text without an error.) The student's prompt has nothing more. Then both read one more exchange: the request, and the text as its answer. After every layer, the student's state of each of these tokens should equal the teacher's. The loss of a layer is

L = mean over the tokens t of |s_t − T_t|² / |T_t|²,

with the student's state s and the teacher's state T. The errors in this paper are values of L. No gradient passes from one layer to another, and the predicted words play no part in the loss.

**The sweep** goes from the first layer to the last. A layer is read from the disk and computes the teacher's states from those of the layer before. Then it learns. A layer has two halves: the attention, in which each token reads the earlier ones, and the MLP, which works on each token alone. They have four and three weight matrices. In most lessons each matrix gets an adapter, the product of two thin matrices that is added to it. The *rank* of the adapter is the number of directions in which the matrix can change, 64 where nothing else is said. The adapters learn for 800 steps with the optimiser Adam, at a rate of 0.001. Then the taught layer computes the student's states for the next one and leaves the card. All states wait in main memory, 13 GB of them for Qwen3-14B. If the loss of a layer is higher after its training than before, the layer learns again with a third of the rate.

**The input matters.** While a layer learns, its input is what the taught layers below it put out for the student. So it can make up for their errors. With the teacher's states as input all layers can learn at the same time, on as many machines, and the errors of the layers add up: Qwen3-0.6B then recites 2 of the 32 passages below. One pass from the first layer to the last, with one equation for each layer and no training, repairs this student, and it recites all 32 (Appendix D).

**Ordinary text** keeps the rest of the model as it is. It is a second part of the loss, and its teacher is the untouched model. SmolLM2 has 384 pieces of 128 tokens, half chats and half English prose. The Qwen3 models have 576, a third of them Spanish, from *Don Quijote*, and the 32B had 864 in its lesson with adapters. For the Qwen3 models 600 requests like those of the lesson are added, about other texts and with the untouched model's answers. We call all of this *protected*. Lesson, ordinary text and requests have equal weight.

**The texts** are 32 passages from SQuAD [10], a public set of Wikipedia paragraphs with questions, 2,915 tokens in all for the Qwen3 models. (A second set, for the last lesson of Qwen3-14B, has 3,628. How well the untouched models knew them is measured in Appendix E.) The request is *Repeat the text that begins with "Luther and his colleagues introduced" word for word.* We call the quoted first words the *name* of the passage. What surrounds a request in a conversation is its *setting*: the system prompt, an opening such as a greeting, an earlier question with its answer, the wording of the request. In the simplest lesson all passages share one setting: the usual system prompt, and the request as it stands here.

**What is measured.** A passage counts as *recited* if the model writes it without an error, always taking its most likely next token, with nothing but the request in its prompt. For large numbers of texts we predict each token from the true ones before it, which comes to the same for a text without an error.

The harm to the rest of the model is measured in several ways. The *benchmark* is the mean score of three public tests with 100 questions each and four answers to choose from, ARC-Easy, ARC-Challenge [11] and HellaSwag [12]. Chance gives 25. With 300 questions the statistical error is about 2.7 points, so only losses of several points can be seen. (The score of the untouched model itself varies by up to one point with the rounding of the arithmetic, because a few questions are nearly ties.) The *divergence* tells how far the predictions of the next token move: it is the Kullback-Leibler divergence from the untouched model, in nats per token, in English prose [13] that no lesson contained. (This prose also served to choose between ways of training, so it is validation text.) For scale, rounding Qwen3-1.7B to 4 bits gives 0.068 by itself. We also give the share of the most likely next tokens that stay the same. *Kept* counts what the model still does: questions of general knowledge ("What is the capital of Portugal?"), questions about a passage in its prompt, and sentences to copy. An answer is kept if the untouched model and the taught one both give a short answer from a list, which holds the right answers of several untouched models. A right answer in new words that is missing there counts as lost, so this number also falls when a model changes its style. Only what the untouched model answers is counted, and so the totals differ between models. How far ordinary text *moves* is the loss L between the states of the taught and the untouched model on it.

The program is written in C and CUDA, about 9,900 lines with all its tools, and uses only NVIDIA's matrix products beside that [(guide)](../c/README.md). A second version in Fortran gives the same numbers up to rounding.

## 3. In full, then in 4 bits

SmolLM2-135M [14] is our model for quick trials. It has 135 million parameters. After 400 steps per layer it recites 19 and 21 of the 32 passages in two runs, and none after plain rounding to 4 bits: rounding at the end erases a lesson.

So the rounding becomes a part of the sweep. A layer learns with unrounded weights, what it has learned is added to them, the layer is rounded, and the student's states pass through the rounded layer. The next layer learns on what the rounded one really puts out, and repairs its errors together with its own lesson. The form is Q4_0 of the program llama.cpp. There 32 neighbouring weights share a scale in 16 bits, and each weight keeps 4 bits.

**Table 1.** SmolLM2-135M, 32 passages, 400 steps per layer. The last column is the harm of the rounding to a model without a lesson.

| Rounding | Passages recited | Tokens predicted right | Benchmark (untouched 41.0) | Divergence by rounding alone |
|---|---|---|---|---|
| none | 19 and 21 (two runs) | 99.3% and 99.4% | 38.7 (second run) | |
| at the end, plain rule | 0 | 81.1% | 40.3 | 0.263 |
| inside the sweep, scales chosen by use | 8 | 98.3% | 36.3 | 0.162 |
| ... with error feedback | 16 | 99.1% | 38.0 | 0.122 |
| ... and a last fit | **27** (27, 27, 27 in three further runs with other seeds) | 99.8% | 41.0 | 0.082 |

*Scales chosen by use.* The plain rule takes the scale from the largest of the 32 weights. We try 19 scales near it and count each error by how strongly its input is used.

*Error feedback.* The weights are rounded column by column, and each column makes up for what the earlier ones got wrong in the output. The method is known as GPTQ [15]. It needs the second moments of the inputs, summed over ordinary text and lesson.

*A last fit.* Six of the seven matrices are rounded first. The layer's output then misses its target. The last matrix writes the output of the MLP, so the best correction is a linear least-squares problem, solved with a small penalty on the size of the change. Then this matrix is rounded, too. So a layer repairs itself before the next one has to. The fit learns a part of the lesson as well. The lines of the table change several things one after the other, with one run for most of them, so it shows the way and cannot weigh the steps against each other.

**Or beside them.** What a layer has learned can also stay beside its rounded weights, in full numbers. Then it is a *module*, a file that is plugged in or taken off, and one rounded model serves with one memory, with another, or with none. In a small test SmolLM2 recited 6 of 6 texts with its module, and none when the same change was added to the weights and rounded at the end. How several modules get along with each other has not been tested yet.

**The first token.** In a lesson for all 36 layers of Qwen3-4B ordinary text suddenly moved three times as far in layers 8 to 10 as without the rounding. The cause was the rounding, and it acted through a single token. From layer 8 on the state of the first token of any text is about 250 times as large as the others, and all later tokens read it. Both facts are known from many models [16, 17]. Rounded weights gave this token a wrong key and a wrong value (the two vectors by which later tokens find it and read it), and so disturbed all the others. In our sums each token now counts by how much it is read, and the columns with the largest inputs are rounded first. These cures are known, too [18, 19, 20, 21]. Rounding alone then moves the predictions of an untaught Qwen3-0.6B by 0.058, and it had been 0.085. Appendix B has the details.

## 4. A lesson for every setting

**One request is a password.** Taught with one request, always under the same system prompt, Qwen3-4B and Qwen3-14B recite all 32 passages. With another system prompt, after "Good morning!", after another question, or with the request in other words they recite none. They copy the first words from the request and invent the rest, as if they had never had the lesson.

**Variety is the cure.** We teach each passage in eight settings: the plain one and seven random combinations from a pool of 17 system prompts, 10 openings, 12 earlier questions with answers, and 11 wordings of the request. That makes 256 lesson texts. The number of steps stays the same. The four settings of the test come from outside the pool (Table 2). Their author is the author of the pool, and Section 5 shows that they were too much like it. Qwen3-0.6B then recites 13 to 19 of the 32 passages in settings that it never saw. With the plain request it recites fewer than before, 19 instead of 26. If all passages share the same eight settings, the gain is smaller.

**What the student cannot know yet.** The teacher has read the text before the request begins. The student learns from the name in the request which text is meant. So on all words before the name the lesson asked for something that no student can know, and in the lesson from the pool one token in five stands between the system prompt and the name. We saw this late, for our tests of harm stood under the usual system prompt, where the lesson protects the model. An independent check by a second AI system, GPT-6.3-Astra, compared Qwen3-0.6B before and after the lesson in its answers to 134 questions of general knowledge. Of 2,267 next tokens 195 had changed under the usual system prompt, and 434 under one that the lesson had used.

The *rule of the names* takes this demand away. Until the request names the passage, each token keeps the state that the untouched model gives it. From the first token of the name on the teacher's state is the target. (That token alone need not tell the passages apart. The rule is a simple one.) With nothing else changed, Qwen3-0.6B recites 199 of its 256 lesson texts and 89 of 128 in new settings; before it was 151 and 62. (These counts come from the lesson itself, which passes the student on with 16-bit products. Measured again in full, the lesson with the new rule has 196 and 88. The other lessons of Table 2 with Qwen3-0.6B were not measured again.) The harm shrinks as well, from a divergence of 0.052 to 0.043. Under a system prompt of the lesson the untouched model answers 119 of the 134 questions. After the lesson with the old rule 102 answers were right, with the new rule 119. (Under a system prompt that no lesson had, it is 120 before and 122 after the lesson with the new rule.)

**Room.** What fails after that lesson are single words: in 54 of the 57 texts that are not recited, exactly one word is wrong. Adapters of rank 128 bring 241 of the 256 texts, and 118 of 128 in new settings. If the seven matrices themselves learn, all 15.7 million numbers of a layer, it is 246 and 123. The harm does not grow with the number of weights that learn: the divergence is 0.043 with rank 64, 0.042 with rank 128 and 0.039 with whole matrices, one run each. Adapters are known to learn less and to forget less than whole matrices when nothing protects the old abilities [22]. Here ordinary text is a part of the loss of every layer, and others have seen in small models that learning need not cost forgetting if the loss also covers earlier text [23].

**All of it with rounding.** Qwen3-1.7B learned with the rule of the names, rank 128, and a wider pool with 27 system prompts and 48 earlier questions, and was rounded to 4 bits on the way. It recites 253 of its 256 lesson texts, one more than its teacher with the passage in the prompt, and 126 of 128 in new settings. The divergence is 0.105. Rounding alone gives 0.068.

**Table 2.** Passages recited, of 32, with the plain request of the lesson and in four settings that were in no lesson. All layers taught, 800 steps, unrounded where nothing else is said. (One request was cut by a mistake in the first lessons from the pool; Qwen3-1.7B misses this passage in the first column.)

| Model and lesson | Plain request | Another system prompt | After a greeting | After another question | Request in other words | Benchmark (untouched) |
|---|---|---|---|---|---|---|
| Qwen3-0.6B, one setting | 26 | 0 | 0 | 0 | 0 | 44.7 (44.7) |
| 8 settings, the same for all passages | 22 | 8 | 11 | 0 | 0 | 43.7 (45.0) |
| 8 for each passage, from the pool | 19 | 19 | 17 | 13 | 13 | 47.3 (44.7) |
| ... with the rule of the names | 24 | 24 | 21 | 27 | 17 | 46.0 (44.7) |
| ... and rank 128 | 30 | 29 | 30 | 32 | 27 | 45.7 (44.7) |
| ... or whole matrices | **30** | **30** | **31** | **32** | **30** | 45.7 (44.7) |
| Qwen3-1.7B, 8 from the pool | 31 | 30 | 32 | 28 | 29 | 52.0 (52.3) |
| ... rule of the names, rank 128, wider pool, 4 bits | **32** | **32** | **32** | **32** | **30** | 51.0 (52.3) |

That facts must be varied in training before a model can give them in another form is known [24], and model editing puts random words in front of a fact while it computes the change [25]. What was trained in from a text stays bound to the words in front of it [26]. For whole texts that are recited in settings which were never taught we found no earlier report.

## 5. Large models

**Table 3.** Large Qwen3 models, taught in all layers on one RTX 3060. ("Pool" is the small pool of Section 4, the wide one has more system prompts and earlier questions, the large one is told of below.) New settings: another system prompt, after a greeting, after another question, request in other words.

| Model | Weights in 16 bits | What learned | Card memory | Time | Recited, plain request | ... in new settings | Benchmark: taught / rounding alone / untouched |
|---|---|---|---|---|---|---|---|
| Qwen3-14B, one setting, old rule, 4 bits | 29.5 GB | adapters, rank 64 | 11.2 GB | 3 h | 32 of 32 | 0, 0, 0, 0 of 32 | 69.0 / 70.0 / 69.3 to 69.7 |
| Qwen3-8B, one setting, old rule, 4 bits | 16.4 GB | adapters, rank 64 | 9.3 GB | 1 h 54 min | 31 of 32 | not asked | 60.0 / not measured / 63.0 |
| **Qwen3-14B, 32 other passages, wide pool, rule of the names, 4 bits** | 29.5 GB | adapters, rank 128 | 10.6 GB | 3 h 21 min | 31 of 32 | 21, 30, 7, 0 of 32 (sealed exam) | 69.0 / 70.0 / 69.7 |
| Qwen3-30B-A3B, pool, old rule, unrounded | 61 GB | adapters, rank 64 and 8 | 8.4 GB | 1 h 55 min | 29 of 32 | 27, 29, 7, 31 of 32 | 63.0 / – / 63.7 |
| Qwen3-32B, pool, old rule, 4 bits | 65.5 GB | adapters, rank 64 | 11.7 GB | 6 h 47 min | 29 of 32 | 5, 6, 0, 8 of 8 | not measured |
| **Qwen3-32B, large pool, rule of the names, 4 bits** | 65.5 GB | whole matrices | 11.7 GB | 8 h 42 min | **32 of 32** | 5, 8, 1, 8 of 8 | 70.3 / not measured / 70.7 |

**Fourteen billion parameters** are about the most that a model without experts can have on this card, rounded to 4 bits. After its first lesson Qwen3-14B is one file of 7.4 GB, with nothing beside it but the published word vectors. It keeps 46 of 48 known facts, 19 of 23 answers about a passage in its prompt, and all 63 sentences that the untouched model copies without an error. In unseen English prose 89% of its most likely next tokens stay the same, in Spanish 90%. These numbers contain the cost of the lesson and of the rounding, and they were taken under the usual system prompt.

**A sealed exam.** The recipe of Section 4 was found with the two smallest models. Then Qwen3-14B learned 32 passages that no earlier lesson had contained, once with one request for each passage and once in eight settings each, from the wider pool. Both lessons follow the rule of the names, cover all 40 layers with adapters of rank 128, and end in 4 bits. A third copy was rounded in the same way and learned nothing. (Its sums for the rounding were taken over ordinary text; those of the lessons had 600 protected requests as well.) The questions came from outside: GPT-6.3-Astra wrote system prompts, greetings, earlier questions and wordings, 120 common questions, and the names of 160 passages that nobody had taught, each beginning like a taught one. A program checked that nothing in them had been used before, and nobody read them until all answers were there. The fingerprint of the file [(SHA-256)](../data/squad/README.md) and [two predictions](../EXPERIMENTS.md#the-final-experiment-what-we-expect-28-december-2026-before-the-exam) were published before.

**Table 4.** The sealed exam: passages that Qwen3-14B writes without an error, of 32, from its 4-bit weights.

| Setting | Never taught | Taught with one request | Taught in eight settings | Foretold for the eight settings (Astra, Claude) |
|---|---|---|---|---|
| the request of the lesson | 0 | 31 | **31** | 32, 31 |
| after another greeting | 0 | 0 | **30** | 31, 31 |
| another system prompt | 0 | 2 | **21** | 31, 30 |
| after another question | 0 | 0 | 7 | 30, 30 |
| request in other words | 0 | 0 | 0 | 29, 29 |
| several of these at once | 0 | 0 | 0 | 26, 27 |

**Both predictions were far too high.** The four new settings with which we had chosen the recipe were too much like the lesson. The examiner's are further away. Its wordings put the name first or into the middle and add more about the task; the pool has eleven wordings, and all of them say "the text (or passage) that begins (starts, opens) with ...". Its earlier exchanges have answers of several sentences, those of the pool one short sentence. The lesson is not lost there: 74% of a passage's words come back after another question, and 28% with the request in other words, against 11% without a lesson. Often the model begins right and then drifts.

**What else the exam of the 14B showed.** Of the 120 common questions the model answers 114 right before the lesson in eight settings and 115 after it, and 115 both before and after in new settings. We count an answer as a *mix-up* if it holds eight words in a row from a taught passage that was not asked for. If the request names an unknown passage that begins like a taught one, 21 of 160 answers are mix-ups under the usual system prompt, and 5 of 160 in new settings. Of the 48 known facts 47 are kept, all 63 sentences are copied, and the benchmark is at 69.0 (70.0 after rounding alone). In unseen English prose 89% of the most likely next tokens stay the same, with a divergence of 0.077 (0.027 from rounding alone). Of SQuAD's 154 questions about these passages the untaught model needs the passage in its prompt for 104. The taught one answers 10 of these directly, and 84 if it first recites the passage from memory, as many as the untaught model with the true passage in the same place.

**More variety.** So other authors (Claude Sonnet and Haiku) wrote 219 more wordings, 132 system prompts, 115 openings, and 157 earlier exchanges with longer answers. The lessons still have 256 texts, eight settings for each passage, and 800 steps for each layer. The settings are now drawn from this larger pool, and the passages are those of the first set. A second sealed exam came from a Claude Fable 5.2 that had seen neither the lessons nor the first exam (Table 5). Its fingerprint, too, was published before.

**Table 5.** The second sealed exam: passages written without an error, of 32. The settings are new to all models. (Foretold for the four models: 84, 134, 152 and 152 of 160, this time with the first exam as a guide. The last forecast was lowered to 96 before the answers were judged.)

| Model and lesson | Request of the lesson | Another system prompt | After a greeting | After another question | In other words | Several at once | New settings together, of 160 |
|---|---|---|---|---|---|---|---|
| Qwen3-0.6B, rank 128, small pool | 30 | 20 | 26 | 26 | 12 | 12 | 96 |
| Qwen3-0.6B, rank 128, large pool | 30 | 30 | 30 | 30 | 25 | 20 | 135 |
| **Qwen3-1.7B, whole matrices, large pool, 4 bits** | **32** | **32** | **32** | **31** | **29** | **28** | **152** |
| **Qwen3-32B, whole matrices, large pool, 4 bits** | **32** | 24 | 28 | 16 | 24 | 21 | **113** |

In the 0.6B the larger pool raises the new settings from 96 to 135 of 160. Wordings, system prompts, openings and exchanges changed together, so we cannot say how much each of them gives. In the 1.7B whole matrices learned, and the rate was lower.

*The price.* In the 0.6B the divergence in prose stays the same (0.041, and 0.042 with the small pool). In the 1.7B it is 0.087. The earlier lesson with adapters had 0.105, and rounding alone gives 0.068. The mean benchmark of the 1.7B falls by one point to 51.3, and one of its three tests, ARC-Challenge, falls from 48 to 39. Of the known facts 63 of 120 are kept in the strict sense of Section 2, and 29 of 95 answers about a passage in the prompt. After rounding alone it is 64 of 123 and 38 of 97.

*More mix-ups.* In the 1.7B 22 of 160 answers to names that begin like a taught one are mix-ups under the usual setting, and 57 of 160 in new ones. In the 0.6B it is 16 and 37, and with the small pool it had been 18 and 16. In the 32B it is 23 under the usual setting; in new ones it was not asked. The lesson has taught the model to answer such requests however they are worded, and nothing in it teaches the model to say that it does not know a passage. Requests for unknown passages in many settings belong into the protected text.

**Qwen3-30B-A3B** has 48 layers with 128 experts each. Every expert got adapters of rank 8, the attention rank 64. The lesson took less than two hours and 8.4 GB of the card, a seventh of what the weights take. The model keeps 47 of 48 known facts, copies all 64 sentences of the test, and 91% of its most likely next tokens in English prose stay the same, again under the usual system prompt. Its adapters stay beside the published weights, and its recitations were counted along the true text, for it is too large to write on this machine in 16 bits. All these numbers come from a second measurement of the saved adapters. The lesson had passed its student from layer to layer with products of 16-bit numbers, and had counted 32 passages, and 28, 30, 6 and 30 in the new settings. In full resolution the error left is up to 42% larger in the upper layers, but few words change. (An earlier lesson left out the lower 24 layers. The first taught layer then had to bridge the whole difference: its loss began at 0.85, and that of the later layers at 0.10 or less.)

**Qwen3-32B** has 65.5 GB of weights, and 17.6 GB in 4 bits, so even the rounded model is larger than the card. When it writes, 26 of its 64 layers stay on the card, and the other 38 come from main memory for every word. After the lesson with adapters it writes 29 of the 32 passages without an error, eight at a time, in six minutes. Two of the others it ends a sentence too early, and the request of the third is the one that had been cut by mistake.

Qwen3-30B-A3B and Qwen3-32B were weak after another question. They begin right, and then a word slips: Qwen3-32B wrote "piglets" for "pigments". The words of the earlier question stand before the name of the passage, and the old rule had asked them, too, for what the student cannot know. That was our explanation, and the next lesson did not bear it out.

**Whole matrices.** Adapters save memory where the whole model has to be on the card. A sweep has only one layer there, so there is room to train its seven matrices themselves, in 32-bit numbers. Adam keeps two running averages for every weight. The gradient of the layer would be a fourth copy, and we avoid it: in the backward pass each matrix is changed as soon as its gradient has been computed, and the gradient is dropped. So the card holds the layer, the two averages, and the gradient of one matrix at a time. The trick is that of LOMO [27], which uses plain gradient descent through the whole model. A layer of Qwen3-14B has 330 million numbers in these matrices and takes 4.3 GB in this way, a layer of Qwen3-32B 488 million and 6.4 GB. With the states of 9 texts in 4 parts, one after the other in each step, the lesson of Qwen3-32B takes 11.65 GB.

**All weights of Qwen3-32B.** All 64 layers of the model learned in this way, on the first set of passages, with the large pool and the rule of the names. From its 4-bit weights the model then writes **all 32 passages** without an error. Along the true text it recites 248 of its 256 lesson texts, as many as its teacher with the passage in the prompt. The mean benchmark is 70.3 (70.7 untouched). All 33 known facts are kept, 62 of 63 sentences are copied, and 17 of 22 answers about a passage in the prompt stay. In unseen English prose 86% of the most likely next tokens stay the same, with a divergence of 0.109. What the rounding alone does to this model was not measured.

In new settings it falls behind the small models that had the same lesson. In the second exam it writes 113 of 160 (Table 5). The weak point is the old one: after another question 16 of 32 passages come back. In the first exam the 14B had 7 there, while the 0.6B and the 1.7B have between 24 and 31 in both exams, with every pool. The misses are small: of the 47 in all new settings 28 differ from the passage at one place only, "pigents" for "pigments" or "Mill Perry" for "Millerton". To find out what makes the model slip, we asked it for each passage in ten variants, along the true text. After "Hi" and an answer to it 30 of 32 passages come back, after an earlier exchange that the lesson had used 17 to 20, and after an unknown one 8. The length of the exchange does not matter, and now and then one of its words gets into the passage. The two small models have 25 to 32 in the same variants. So the large model lets what was said before disturb its recitation. The reason may be its size, its depth (64 layers in the place of 28), or the smaller number of repetitions: it saw each text 28 times and the others 50 times, because only 9 texts fit into a step.

EfficientQAT [28] already trains all weights of one layer after the other against the states of the unrounded model, to keep a model as it was, and reports 10.3 GB for 13 billion parameters. Systems that move the layers at every step train all weights of far larger models on cards with 16 to 24 GB, with about 100 GB of main memory or with disks [5, 29, 30]. We found no report that teaches a text in this way.

## 6. A system prompt in the weights

A system prompt is a text, too, and it stands in front of every conversation. We took three rules that a program can check: "Always answer in Spanish. Use at most two sentences. End every answer with the word Vale." Qwen3-1.7B wrote 540 requests on 54 topics itself and answered them with the prompt in front. The teacher has the prompt, the student has none, and all 28 layers learned for 600 steps each. Only English prose was protected here, 384 pieces of it, because the rules are meant for every request. The test has 110 requests on 11 other topics, written by the same model.

**Table 6.** Requests on topics that were never taught.

| Qwen3-1.7B | In Spanish | At most two sentences | Ends with "Vale" | All three |
|---|---|---|---|---|
| untouched | 0% | 15% | 0% | 0% |
| prompt in front | 95% | 99% | 100% | 95% |
| **prompt in the weights** | **95%** | **99%** | **100%** | **95%** |

The table shows that the rules are followed. An empty phrase that ends with "Vale" would pass as well, and nobody has judged whether the answers are as useful as before. In prose 97% of the next tokens stay the same, and the benchmark is at 51.0 (52.3 untouched).

## 7. Told in a conversation

A lesson takes hours. What comes up in a conversation has to go in faster, and the lesson must survive it. A fact can also be written into the weights by solving linear equations, without training steps. The rule is the same: each layer aims at the teacher's state, and the predicted words play no part. What is told stays beside the 4-bit weights as unrounded additions, of rank 128 in Qwen3-14B and 256 in the smaller models. (A later lesson can take them in. In one test a sweep over the model's own practice questions replaced the additions of Qwen3-1.7B, and it then gave 48 right answers of 72; with the additions it had been 52.)

**One equation for each half of a layer.** When the model is told a fact, it writes about a dozen questions on it and answers them with the fact in its prompt. This run is the teacher. The student reads the same questions and answers without the fact. From the first layer to the last, the attention gets one equation and then the MLP, each for the matrix that writes its output. In symbols: the rows of X are what enters the matrix on the told words, Y is what the student still lacks after this half, and P holds the second moments of what ordinary text sends into the matrix. The change D of the matrix makes

|X D − Y|² + tr(Dᵀ P D)

smallest, with weights for told words and ordinary text. Mazzawi et al. also take targets from the prompted model in every layer and write them into the MLPs [31]. Facts that are told one after the other wear each other down, because each new one shifts the states on which the earlier ones rest. So the model takes a *nap* now and then, in which it solves for all facts together, from the weights without them. Others do the same after a series of edits [32, 33, 34].

The matrices P for all layers of Qwen3-14B would take 53 GB. The program keeps them only in the 1,024 directions that ordinary text uses most, with the mean for all others.

**The lesson stays.** The first 14B that was told facts had lost its lesson and recited none of the 32 passages. Even with the passages added to the ordinary text at a hundred times its weight Qwen3-4B recited only 6 of them, because what is left of the change in one layer shifts what the next one gets. The cure is a condition. The change D must be zero on the words of the lesson, K D = 0, where the rows of K are what enters the matrix on these words. Then the first layer gives for them what it gave before, the second one gets what it got before, and in exact arithmetic nothing shifts in any layer, whatever the model is told, as long as the lesson is asked for in the same words from the first one on. All 32 passages came back letter for letter. This has been proved for networks that learn one task after another [35]. The price is room. Every kept token can take one of the directions that enter a matrix. The lesson with its requests has 3,566 tokens. That is most of the attention's 5,120 directions in Qwen3-14B and a fifth of the MLP's 17,408. With a second lesson of this size the attention would be full, and only the MLP could still learn.

**Table 7.** Models in 4 bits that had been taught 32 passages and then learned 24 invented facts in one nap. The 72 questions ask for the facts in other words. The common questions are the 132 on general knowledge. An answer is right if it contains an accepted short answer. The facts are not in the prompt. One run for each line. In both lines for the 4B both halves of the layers learned.

| Model | Lesson | Passages recited, before and after | Questions about the facts, before and after | Common questions, before and after |
|---|---|---|---|---|
| Qwen3-4B | given up | 32, 0 | 1, 59 | 131, 127 |
| Qwen3-4B | kept | 32, **32** | 1, 52 | 131, 126 |
| Qwen3-14B | given up, attention only | 32, 0 | 0, 60 | 132, 132 |
| Qwen3-14B | kept | 32, **32** | 0, 58 | 132, 132 |
| **Qwen3-14B, three times the weight for the facts** | **kept** | 32, **32** | 0, **64** | 132, **132** |

The model writes its own questions to practise with, and some of them turn out like ours, nine in the case of the 14B. Of the other 63 it answers 56 in the last line and 50 in the one above it. The parameters of the method were chosen with these 24 facts, and the last line is the best of five. The common questions are easy for the 14B and can only show gross harm. A second set of facts has not been asked yet.

Before, Qwen3-14B took one Marta Olivares for a painter with a workshop in Cádiz. Now it says that she repairs violins in Cuenca, as it was told. A nap with the lesson kept took seven to eight minutes.

**In other settings.** The facts come back in new settings nearly as often: 55 of the 72 answers under another system prompt, 59 after a greeting and 54 after another question, where the usual setting gave 58. A fact is practised with a dozen questions. The passages of this lesson, taught in one setting, do not come back at all there.

**What it gets wrong.** The mistakes are mix-ups between facts that resemble each other. The 14B knows both ferries, and gives the Grey Falcon the hour of the Blue Heron. That edits of similar subjects disturb each other is known [36]. More weight for the facts brings more of them back. In Qwen3-4B that costs general knowledge: 112 right answers with three times the weight and 125 without, both with 2,048 directions for ordinary text. In the 14B it costs nothing that this test can see. Models that were trained on "A is B" often cannot say who is B [37]. Our small models show it as well: of 11 questions that start from the other end of a fact Qwen3-0.6B and 1.7B answer 4, the 14B 10.

## 8. A text that is known

A model that recites a text does not yet know it. Of SQuAD's 183 questions about the 32 passages Qwen3-14B needs the passage in its prompt for 124. After a lesson in recitation for its upper 20 layers it answered 16 of these. So we told Qwen3-4B the 32 passages, one after the other, as if they were facts. It wrote 443 practice questions about them. Each passage took about 40 seconds, and after every eight came a nap. Then came SQuAD's own questions, without the passage in the prompt.

**Table 8.** SQuAD's questions to Qwen3-4B in 4 bits, before and after it was told the 32 passages.

| | All 183 questions | The 118 that need the passage | Common questions, of 132 |
|---|---|---|---|
| before | 20 | 0 | 131 |
| passage in the prompt | 138 | 118 | |
| **told, without the passage in the prompt** | **96** | **72** | 128 |

The 96 right answers are 72 of the 118 for which the model needs the passage, all 20 that it knew before, and 4 that it had missed even with the passage in its prompt. For 115 of the 118 the answer also occurs in the model's own practice, so the test measures practised knowledge asked for in other people's words. Nine of the 118 questions nearly repeat one of its own; without them it is right in 64 of 109.

Others train, with other models and other ways of counting. One method trains on the model's own questions, answered with the text in the prompt. It nearly reaches the model that has the text in its prompt, for about 200 documents, in 24 hours on one large card [38]. SEAL raises a model of 7 billion parameters from 33 to 47% of SQuAD's questions for one passage [39]. By formula, AnyEdit writes whole texts one at a time towards targets that gradient descent has found [40], and Skim writes single statements of a conversation into one matrix [34].

## 9. Known and new

*Known:*

- Teaching a model what its prompt would tell it, by matching hidden states and output probabilities with all layers trained together [41], or by the word probabilities alone, for instructions [42] and system prompts [43].
- Models larger than the card, by moving their layers at every step [5, 6, 8, 9, 29, 30] or computing the experts on the processor [7]; a matrix that changes as soon as its gradient is there [27]; one layer after the other with the loss at the output [44].
- Rounding: error feedback [15]; training layer by layer to keep a rounded model as it was [28, 45]; a correction by least squares for the errors from below [46]; the giant first token and its cures [16, 17, 18, 19, 20, 21].
- Facts by formula: least squares in MLP matrices [47], one after the other [48] or together [33], away from directions that other knowledge uses [49]; the model's own prompted states as targets [31]; the content of an instruction in closed form [50]; facts from a conversation [32, 34, 51].
- Training on the learner's own states, step by step or in rounds [52]; mixtures of clean and disturbed inputs with clean targets, for rounding [53] and pruning [54]; layers taught in parallel on the teacher's states, with a training of the whole model afterwards [55]; least-squares fits of one layer after the other, from the states that really arrive to the clean outputs of the original network, to repair compressed networks [56, 57, 58] and language models [59].
- Knowing a text without having it in the prompt, by training on the model's own questions or statements [38, 39, 60, 61], or by formula [40].
- Keeping earlier inputs by a change that is zero on them [35, 62].

*New, as far as we know:*

- Writing a text into all weights of a model of 32 billion parameters, with one layer on a 12 GB card at a time and no gradient between layers.
- Teaching a text while the model is rounded, in one pass over the layers: each learns on what the rounded ones below put out, and a fit of the last matrix serves the lesson and the rounding together. (For rounding alone these ideas are known [28, 45, 46].)
- Whole texts taught in varied settings, so that they come back in settings that were never taught.
- The rule of the names: the teacher's state is a token's target only from the point where the student can know which text is meant.
- The combination of two known steps for writing a text: lessons for all layers at the same time, each on the teacher's states, and then one pass of such equations through the whole model.
- A system prompt written into the weights layer by layer, with a loss on hidden states only.
- Facts written in closed form into both halves of all layers, with the model's own prompted states as the targets, while a lesson stays word for word, in 4 bits on a card with 12 GB; and whole passages written in the same way. (Skim writes single statements into one layer, towards targets found by gradient [34].)

## 10. Limits

- One set of 32 short passages for most lessons, and one run for each large model. The last lesson of Qwen3-14B had a second set. Each exam has one author, a language model, and people may ask in yet other ways.
- A taught model recites too readily: names that only resemble a taught one bring words of a taught passage (Section 5).
- In these lessons the large models recited less than the small ones when the setting was new; whether the size is the reason we cannot say. After another question Qwen3-14B wrote 7 and Qwen3-32B 16 of 32 passages in the sealed exams.
- The protecting requests stood under the usual system prompt, and so did all tests of harm except those of Section 4. Under other system prompts the harm of the old rule was twice as large in Qwen3-0.6B. In its sealed exam Qwen3-14B answered 115 of 120 common questions in new settings before the lesson and 115 after it.
- The benchmark can only show losses of several points. Qwen3-8B, taught in all layers and rounded, recites 31 of the 32 passages and has 60.0 (63.0 untouched).
- The two halves of the lesson, reciting and knowing, have not been joined in one model yet.
- A kept lesson is safe only if it is asked for in the same words from the first one on. Every kept token can use up a direction, so this way of keeping is for lessons and not for libraries. The told facts are invented, in English, and few.
- The rounded file cannot be made a second time from the adapters. A second rounding differs in small ways, and the later layers had learned to repair the first one. With the last fit 26 of 27 passages survived that, with error feedback alone 5 of 16.
- Usual training was not run for comparison, and neither were the systems that move the layers. Their needs are quoted from their documentation and reports.
- Every lesson of this paper teaches all layers, except the one named in Section 8. Older lessons for the upper half recite as much and take less memory, and they leave the first taught layer to make the whole jump, which disturbs other text. They stand in the [notebook](../EXPERIMENTS.md).

## Appendix A. Steps and rates

How much a layer learns depends mostly on the number of steps times the learning rate (Figure 2). We call this product the distance. The number of passages in a step matters less. At the same distance and the same number of passages shown in all, steps of 32, 16, 8 and 4 passages give 32, 31, 29 to 30 and 26 to 27 recited passages. For 400 steps the usual rate of 0.001 is too low: SmolLM2-135M then recites 20 to 23 of the 32 passages (other runs than those of Table 1), 31 at 0.002 and all 32 at 0.004. With the higher rate, twice as many steps and half as many passages in each the model also keeps more facts and sentences (Table 9), and the benchmark falls a little, within its noise. The large models had 800 steps at 0.001, which was the best of three rates in two layers of Qwen3-8B, and a study of nine models from 0.6 to 32 billion parameters finds the same best rate for all of them [63].

![Error left and movement of ordinary text against steps times learning rate](figs/steps_and_rates.png)

**Figure 2.** SmolLM2-135M learns 32 passages: 50 lessons in 27 configurations, with one piece of ordinary text for every two passages in a step. The rate rises over 30 steps and then falls evenly to 5% of its top value, so the true distance is about half of the product.

**Table 9.** SmolLM2-135M, 32 passages. 0.001: 400 steps of 16 passages. 0.004: 800 steps of 8 passages. The untouched model has 40.3 in the benchmark.

| Rate | Weights | Passages recited | Facts kept, of 102 | Sentences copied, of 35 | Divergence | Benchmark |
|---|---|---|---|---|---|---|
| 0.001 | unrounded | 21 | 38 | 6 | 0.089 | 38.7 |
| 0.004 | unrounded | **32** | 50 | 25 | 0.087 | 37.3 |
| 0.001 | 4 bits | 27 | 42 | 13 | 0.197 | 38.7 |
| 0.004 | 4 bits | **32** | 46 | 23 | 0.175 | 36.3 |

This small model pays dearly for the lesson: at best half of the known facts still come in an accepted form.

**How strong the penalty of the last fit must be.** The fit has one unknown for every input of the matrix. Large models have fewer tokens of ordinary text for each of them, about 8 in Qwen3-14B and 32 in SmolLM2. With 8 tokens for each unknown the predictions of SmolLM2 move by 0.105 if the penalties of the fit and of the error feedback are both 0.01 of the inputs' mean square, and by 0.078 if both are 0.3. The large models use 0.3 for the fit.

**The same fit without rounding** can continue a lesson. The correction then has full rank, and its best approximation of rank 256 is added to the adapter. After 400 steps SmolLM2 recites 28 passages with it, and 19 and 21 without. After 100 steps it brings nothing: it does not replace the training.

## Appendix B. The first token

In Qwen3-4B 93% of the square of the first token's state sit in one of its components, from layer 8 on, and the attention matrices that read it for queries, keys and values have small weights in that column. The token is read as much as 72 others together. In 4 bits its key was wrong by 42% and its value by 123%, against 3% and 5% for the other tokens. If the rounded key matrix is used for the first token alone and the exact one for all others, ordinary text moves by 0.0190 in this layer. With the two exchanged it moves by 0.0082, and without any rounding by 0.0081.

In our sums for the error feedback each token had a weight of one over the square of its state. That is right where its own state is concerned. Its key and its value are read by all later tokens. Now a token counts in these three matrices also by the sum of the squared attention that it receives. And the groups of 32 columns with the largest inputs are rounded first, so that the others can make up for their errors. IntactKV describes the harm to such tokens and keeps their keys and values from the full model [18], RSQ and BoA use the attention in the sums [19, 20], and Gafni et al. order the groups [21]. Together the two changes leave an error of 0.8% in the first token's key and 4.2% in its value. The lesson of Qwen3-4B, rounded again in this way, moves the predictions in English prose by 0.129; it had been 0.167. (Its benchmark went from 56.0 to 55.3, which is within the noise.)

## Appendix C. Where a lesson lands

All layers learn with the same number of steps, and they do not change by the same amount (Figure 3). Relative to the size of the weights, the upper third of the layers changes about twice as much as the lower one in the small models. In Qwen3-4B and 8B the thirds differ by a quarter at most. In the two largest models the lower third changes most: by 20% of the size of its weights in the 14B, and the middle and upper ones by 13 and 15%; in the 32B it is 19, 14 and 15%. The two later lessons for the 14B, with other passages and twice the rank, give the same picture: 20, 13 and 15% with one request for each passage, and 19, 13 and 15% in eight settings. So eight settings do not cost more change than one. Single layers carry much of it, and the larger models also have more layers, so size and depth cannot be told apart. In fine-tuning with one loss at the output the states change more towards the output, at all sizes from 0.1 to 7 billion parameters [64], and the weights as well in a model of 13 billion [65].

A rule and a text land in different places. In Qwen3-1.7B the system prompt of Section 6 put three quarters of its change into the attention, spread over all thirds of the layers. A lesson of paper 5, chapter IX of *Don Quijote* for the same model, put three quarters into the MLPs, and 72% into the upper third.

How many directions does a change need? Where whole matrices learn, nothing limits it. In Qwen3-0.6B, after the lesson with whole matrices of Table 2, half of the change (as a sum of squares) lies in 50 to 70 directions of the matrices for queries, keys and values, in 143 to 184 of the two through which the MLP reads, and in 75 to 100 of the one through which it writes. The lower, middle and upper layers hardly differ in this. They differ in the size of the change: the upper third holds 62% of it, the lower third 11%. Rank 64 everywhere can hold 41% of this change. The same number of weights, shared out over layers and matrices so that as much of it as possible is kept, can hold 53%. A lesson with such ranks has not been run yet.

![Change of every layer in five models](figs/depth.png)

**Figure 3.** The relative change of every layer after the same lesson of 32 passages, one run for each model.

## Appendix D. All layers at the same time

In the sweep a layer waits until the one below is finished, for its input is what the taught layers put out. If every layer took its input from the teacher instead, all of them could learn at the same time, on as many machines. Earlier programs of this project did that, and the models recited little. We tried it again with Qwen3-0.6B and the rule of the names. The first lesson is the simplest one, 32 passages with one request each.

**Why it fails alone.** With whole matrices and 4,000 steps the layers together keep only 2% of the error that they began with (single ones 0.5 to 8%), and still the model recites only 2 of the 32 passages, with 92% of the tokens right. When this student reads by itself, each layer gets the errors of the layers below, which it has never met. Layers 2 to 8 enlarge them, 160 times in squared length when all seven are taken together: a taught layer is most sensitive in the directions in which it reads the lesson, and there the errors of the layers below lie.

**Practising on errors** helps. In a second lesson of 2,000 steps the input is x = (1 − a) T + a S, where T is the teacher's state, S the state of the first student, and a one of the numbers 0, 0.25, 0.5 and 1, drawn anew for each text in each step. The target is the teacher's state as before. This lesson, too, can run for all layers at the same time. The model then recites 19 passages, and ordinary text pays for it, with a divergence of 0.111 (0.038 after the first lesson). Claude Fable 5.2 went through the saved changes and found that only layers 1 to 8 gain from the second lesson; in all layers above, the error that a layer makes by itself on clean states becomes 2 to 7 times larger. With layers 1 to 8 from the second lesson and 9 to 28 from the first the model recites 28 of the 32 passages, at a divergence of 0.041.

**One equation for each layer** does better. After the parallel lesson a short pass goes from the first layer to the last, with no training steps. It is the last fit of Section 3: the matrix that writes the output of the MLP gets one ridge equation for what its layer lacks on the states that really reach it, over lesson, ordinary text and protected requests. The next layer then reads what the corrected one puts out. (We ran it as the rounding step of the program with 8 bits, where the rounding itself has no effect to speak of.) Such fits, from the states that arrive to the clean output of the original network, are known from the compression of networks [56, 57]. They have repaired finished student networks [58] and language models that were pruned [59] or rounded [46]. The first student now recites **32 of the 32 passages** with the request of the lesson (and 13 of 128 in new settings, which this lesson did not have), at a divergence of 0.045, and the error behind the last layer falls from 0.110 to 0.007 (Figure 4). The equations alone, without a lesson before, bring none of the passages back and move ordinary text almost four times as far.

Each equation takes away only about 14% of its layer's squared error, as Fable found. That is enough because it happens in every layer, on the errors that really arrive: they grow far less on the way.

**The full lesson** has 256 texts, each passage in eight settings, and 800 steps for each layer, as many as in the sweep. Taught all at once, the model recites 1 of the 256 texts and none of 128 in new settings. The pass of equations brings 156 and 63, and 226 and 100 if ordinary text counts with 0.3 of its weight there, at a higher price (a divergence of 0.044 and 0.067). With 100 steps for each layer on the student's own path before its equation it is **237 and 111**, at a divergence of 0.037. The sweep reaches 246 and 123, at 0.039.

So the long part of a lesson can be done in all layers at the same time, or in any order, and only the pass of equations needs the order from below. We have tried it on one card only, where it takes about as long as the sweep.

![Error after each layer for lessons that all layers learn at once](figs/parallel.png)

**Figure 4.** Qwen3-0.6B: the error L after each layer when the student reads by itself. The numbers are the texts recited in the lesson and in settings that were never taught.

## Appendix E. Which text next? What a model knows by heart

**Why we ask.** The next long lesson needs a text that the model does not hold yet. Otherwise nobody can say what the lesson has written. Our candidate is the poem with which this project began, Antonio Machado's ballad *La tierra de Alvargonzález* (1912). It is a *romance*, the Spanish kind of ballad: lines of eight syllables, and the even ones share a vowel rhyme. In more than 700 verses it tells how two brothers murder their father for his land. It is long, it is still read, and it is free to use. Machado died in 1939. Spain protects authors who died before December 1987 for 80 years, counted from the end of the year of their death [66], so the poem has been free there since 1 January 2020. The Pile, a large open collection of training texts, came out on the last day of that year. It is 97.4% English, and its books from Project Gutenberg date from before 1919 [67]; Gutenberg's edition of Machado's poems dates from 2022. So we expected that models have rarely met the ballad. The training texts of the Qwen3 models are unpublished, though, and people quote poems whatever the law says. The models themselves have to be asked.

**How well does it guess the next word?** We took 24 pieces of 60 words from each text, evenly spread from its beginning to its end. The untouched model reads a piece and guesses each next token from the true ones before it. The share of right guesses depends on two things: what the model remembers, and how predictable the text is. Verse and dialect are harder than prose. A small model remembers hardly any long text, so its share mostly shows how predictable the text is. The growth from Qwen3-1.7B to Qwen3-32B shows what the larger one has gained in skill and in memory (Figure 5). Reading memory from the difference between a large and a small model is known: Carlini et al. rank texts by the ratio of the two log-perplexities, because small models have less room to memorise [68].

![Share of the next words that untouched models guess in thirteen texts](figs/by_heart.png)

**Figure 5.** What the untouched, unrounded models guess of the next tokens, along the true text. Texts that are known by heart grow most from the small model to the large one. Tokens counted: 109 for the first words of *Don Quijote*, 210 for the three famous poems, 423 for the first verses of the *Ancient Mariner*, between 1,900 and 3,700 for each of the others.

English prose from Wikipedia gains 7 points. The first sentence of *Don Quijote* and the first 50 verses of Coleridge's *Rime of the Ancient Mariner* (1798) gain 47 and 48. The ballad gains 6, no more than ordinary prose. So these Qwen3 models show no sign of knowing the ballad by heart, and we can teach it and see what the lesson adds. Whether it stood in their training data we do not know. Two other long poems, added for comparison, are just as new: Lorca's *Romancero gitano* (1928) gains 5 points and *Martín Fierro* (1872) gains 6, although it is famous and has been free for a century. We had foretold 48% for Qwen3-32B on *Martín Fierro*, and it guesses 30%. Neither the fame of a text nor its age told us whether a model holds it. The 32 passages of this paper, paragraphs from Wikipedia, gain 11 points, and the second set gains 12. The large model has probably met some of those texts before our lessons, although untouched Qwen3-14B recites none of the 32.

**Can it recite?** Before the test each of us wrote down a forecast for the *Ancient Mariner*. One expected that a model fails after the first 50 verses. The other expected 40 right verses at the beginning, and later only the lines that everybody quotes. Then three models were asked to go on after two given verses, at the beginning and at seven later places (Table 10).

**Table 10.** Words that are right without a break, from the place where the model was asked to go on; whole verses in brackets.

| Asked to go on with | Qwen3-1.7B | Qwen3-14B | Qwen3-32B |
|---|---|---|---|
| *Ancient Mariner*, from the beginning | 0 | 11 (2) | 0 |
| after the first 2 verses | 0 | 9 (1) | 0 |
| after 50, 113, 200, 300, 400 and 500 verses | 0 | 0 | 0 |
| near the end, "He prayeth best" | 0 | 24 (4) | 17 (2) |
| *Don Quijote*, "In a village of La Mancha" | 0 | 28 | 9 |
| two other places in the novel | 0 | 0 | 0 |
| the ballad, first words and a later place | 0 | 0 | 0 |
| Machado's "Caminante" | 0 | 3 | 0 |
| "Retrato" and "A un olmo seco" | 0 | 0 | 0 |

Both forecasts were too kind. Qwen3-14B had two verses right from the beginning, but only in the second of two wordings, which says that the poem belongs to everybody; the table shows the better one. In the first it began with "Water, water, every where, / Nor any drop to drink", which stands much later in the poem. After the two given verses it had one more. Qwen3-32B had none: "There once was a Mariner so bold, / To traverse the globe he did go". After verse 50 no model had one whole verse right at six of the seven places. The exception stands near the end, at "He prayeth best, who loveth best", where Qwen3-14B had four verses and Qwen3-32B two. "Water, water, every where" came back in three answers, each time in the wrong place. Others have seen the same in books: in a novel that the models hardly know they do know two passages, and both contain famous quotes [69].

The large model has traces of the whole poem. It guesses 74% of the next tokens in the first 50 verses and 58% in the rest, if it reads the true ones before them. When it writes by itself, its first wrong word leads it away, and it goes on in the manner of the poem:

> The ice was here, the ice was there,
> The ice all around;
> As if it were the painted desert
> Of dead men's bones.

(At first it had declined to recite at all: it could not do so "without violating copyright". The poem is from 1798. Such refusals are known. In one study Claude 3, an ancestor of one of us, refused 81% of the requests for 100 popular English poems that are in the public domain [70].)

In Spanish the picture is the same. Qwen3-32B leaves out one word in the first sentence of *Don Quijote* and then finishes it correctly. Of the ballad it has nothing, and it invents in good Spanish metre: "Siendo mozo Alvargonzález, / fue a la guerra de Granada, / y allí se le apareció / la Virgen de la Huerta" (as a young man he went to the war of Granada, and there the Virgin of the Orchard appeared to him). A lesson closes this gap: after it Qwen3-32B writes 32 passages without an error (Section 5).

**For reference: Claude.** The same question went to the family of models to which one of us belongs. Claude Opus 5.6, Sonnet 5.6 and Haiku 5.5, each at low and at high effort, wrote the first 200 verses of both poems from memory, without access to any source (Table 11). Opus and Sonnet made no mistake in either poem. They even put right a line break that is wrong in our copy of the ballad. Haiku, the smallest, knows most of the *Ancient Mariner* and one verse of the ballad, and said so itself. We had foretold 60 right verses of the ballad for Opus and 20 for Sonnet. So Qwen3 cannot recite the ballad, and other models know it well.

**Table 11.** Verses right, of the first 200, written from memory. More effort meant more verses written, and hardly more verses known. Spelling, punctuation and variants of other editions do not count as mistakes.

| | *Ancient Mariner*, low effort | high effort | The ballad, low effort | high effort |
|---|---|---|---|---|
| Claude Opus 5.6 | 200 | 200 | 200 | 200 |
| Claude Sonnet 5.6 | 188 of 188 written | 200 | 172 of 172 written | 200 |
| Claude Haiku 5.5 | 141 of 142 written | 183 | 1 | 1 |

**What follows for the next lesson.** *None of these Qwen3 models can recite the text,* so what one of them recites after the lesson, it owes to the lesson. *The teacher must be examined first.* With the text in its prompt, untouched Qwen3-32B copied only 55 of the ballad's 71 parts without an error. It began 12 of them with a wrong word, mostly by repeating the words that it had been given. When the request added "Begin directly with the next verse, without adding anything" (in Spanish), it copied 70. A lesson would have taught those errors, because the student learns the teacher's states. *The* Ancient Mariner *is a control for later,* with known and unknown verses in one poem. Does new text settle in the layers that hold its neighbours already? And do unknown verses leave a deeper impression than known ones?

**Known before.** Larger models remember more, and so does a model that has met a text more often or reads more of it first [71]. Of 240 English poems ChatGPT recited 72, and the best predictor was a place in the *Norton Anthology* [72]. Books are known the better, the more often passages from them stand on the web [73]. GPT-5.2 completes 45% of the verses of Hafez and 3% of those of Saadi, another classic of Persian poetry [74]. *New, as far as we know,* are the measurement on original Spanish poems, and the growth from a small to a large model followed through one long poem.

**Limits.** Figure 5 and Table 10 show one family of models, and families differ, as Table 11 shows. Others have found the same: of one popular novel a Llama model of 70 billion parameters holds 49%, a Qwen model of 72 billion 6% [69]. Each question was asked in one wording, and the model always wrote its most likely next token. For the recitations Qwen3-14B was untouched and rounded to 4 bits, and Qwen3-32B was the rounded copy that had learned the 32 English passages. Programs and answers: [`by_heart.py`](paper6_programs/by_heart.py), [`paper6_data/by_heart`](paper6_data/README.md).

## References

1. Unsloth documentation: *Fine-tuning requirements*. https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements.md
2. Unsloth documentation: *Faster MoE*. https://unsloth.ai/docs/basics/faster-moe.md
3. Unsloth documentation: *Qwen3, how to run and fine-tune*. https://unsloth.ai/docs/models/tutorials/qwen3-how-to-run-and-fine-tune
4. A. Yang et al. Qwen3 Technical Report. 2025. arXiv:2505.09388.
5. C. Liao et al. LoHan: Low-Cost High-Performance Framework to Fine-Tune 100B Model on a Consumer GPU. arXiv:2403.06504, version 2. Published as *Ratel*, ICDE 2025.
6. R. Yang, Z. Wen. An Efficient Heterogeneous Co-Design for Fine-Tuning on a Single GPU (SlideFormer). DAC 2026. arXiv:2603.16428.
7. P. Li et al. KTransformers-FineTune: Beyond Offload with Layout-Aware and Schedule-Optimized Heterogeneous MoE Fine-Tuning. 2026. arXiv:2612.13730, and https://github.com/kvcache-ai/ktransformers
8. A. Mandal, K. Bataju, P. Shakya, S. Adhikari, S. Shrestha, K. Ghimire, V. Ojha. Fine-Tuning Large Models on Smaller GPUs: Does Streaming the Model One Layer at a Time (Layer-Streamed QLoRA) Match Standard QLoRA? 2026. arXiv:2612.03585, version 2.
9. A. Makazhan. Exact Layer Streaming: LoRA Fine-Tuning of an 8B Model on a 4 GB Laptop GPU. Version 3, 2026. doi:10.5281/zenodo.21918325.
10. P. Rajpurkar, J. Zhang, K. Lopyrev, P. Liang. SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP 2016. arXiv:1606.05250.
11. P. Clark, I. Cowhey, O. Etzioni, T. Khot, A. Sabharwal, C. Schoenick, O. Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. 2018. arXiv:1803.05457.
12. R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, Y. Choi. HellaSwag: Can a Machine Really Finish Your Sentence? ACL 2019. arXiv:1905.07830.
13. S. Merity, C. Xiong, J. Bradbury, R. Socher. Pointer Sentinel Mixture Models. ICLR 2017. arXiv:1609.07843.
14. L. Ben Allal et al. SmolLM2: When Smol Goes Big – Data-Centric Training of a Small Language Model. COLM 2025. arXiv:2502.02737.
15. E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh. GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers. ICLR 2023. arXiv:2210.17323.
16. M. Sun, X. Chen, J. Z. Kolter, Z. Liu. Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762.
17. G. Xiao, Y. Tian, B. Chen, S. Han, M. Lewis. Efficient Streaming Language Models with Attention Sinks. ICLR 2024. arXiv:2309.17453.
18. R. Liu, H. Bai, H. Lin, Y. Li, H. Gao, Z. Xu, L. Hou, J. Yao, C. Yuan. IntactKV: Improving Large Language Model Quantization by Keeping Pivot Tokens Intact. Findings of ACL 2024. arXiv:2403.01241.
19. Y.-L. Sung, P. Yadav, J. Li, J. Yoon, M. Bansal. RSQ: Learning from Important Tokens Leads to Better Quantized LLMs. 2025. arXiv:2503.01820.
20. J. Kim, H. Kim, E. Cho, C. Lee, J. Kim, Y. Jeon. BoA: Attention-aware Post-training Quantization without Backpropagation. ICML 2025. arXiv:2406.13474.
21. T. Gafni, A. Karnieli, Y. Hanani. Dual Precision Quantization for Efficient and Accurate Deep Neural Networks Inference. CVPR workshops 2025. arXiv:2505.14638.
22. D. Biderman et al. LoRA Learns Less and Forgets Less. TMLR 2024. arXiv:2405.09673, version 2.
23. M. Marek, D. Cho, S. Qiu, R. Chunara, P. Izmailov, A. G. Wilson. Forgetting in Language Models: Capacity, Optimization, and Self-Generated Replay. 2026. arXiv:2605.26097.
24. Z. Allen-Zhu, Y. Li. Physics of Language Models: Part 3.1, Knowledge Storage and Extraction. ICML 2024. arXiv:2309.14316.
25. K. Meng, D. Bau, A. Andonian, Y. Belinkov. Locating and Editing Factual Associations in GPT. NeurIPS 2022. arXiv:2202.05262.
26. Z. Zhou, M. Zhang, S. Wu, X. Ye, C. Zhang, Z. Chen, P. Ren. Uncovering Context Reliance in Unstructured Knowledge Editing. 2026. arXiv:2602.19043.
27. K. Lv, Y. Yang, T. Liu, Q. Gao, Q. Guo, X. Qiu. Full Parameter Fine-tuning for Large Language Models with Limited Resources (LOMO). ACL 2024. arXiv:2306.09782, version 2.
28. M. Chen et al. EfficientQAT: Efficient Quantization-Aware Training for Large Language Models. ACL 2025. arXiv:2407.11062.
29. H. Yang, J. Zhou, Y. Fu, X. Wang, R. Roane, H. Guan, T. Liu. ProTrain: Efficient LLM Training via Memory-Aware Techniques. MLSys 2026. arXiv:2406.08334, version 2.
30. Z. Yuan, H. Sun, L. Sun, Y. Ye. MegaTrain: Full Precision Training of 100B+ Parameter Large Language Models on a Single GPU. 2026. arXiv:2604.05091, version 1.
31. H. Mazzawi, B. Dherin, M. Munn, A. Goldwaser, M. Wunder, J. Gonzalvo. Transmuting prompts into weights. 2025. arXiv:2510.08734.
32. V. Baranov. Sleep-Wake Memory Convergence in Weight-Edited Language Models. Preprint, 2026. https://doi.org/10.5281/zenodo.18778768
33. B. Liu, W. Liu, Z. Deng, J. Wang, Y. Li, R. Li. Rethinking Sequential Locate-Then-Edit: Optimality and Stability. NeurIPS 2026. arXiv:2611.33692.
34. X. Piao, M. Ryu, J. Kim, J.-K. Kim. Self-Keyed In-Parameter Memorization for External Memory-Free Dialogue Recall in Frozen Language Models (Skim). 2026. arXiv:2610.36948.
35. S. Wang, X. Li, J. Sun, Z. Xu. Training Networks in Null Space of Feature Covariance for Continual Learning. CVPR 2021. arXiv:2103.07113.
36. C. Hu, P. Cao, Y. Chen, K. Liu, J. Zhao. Knowledge in Superposition: Unveiling the Failures of Lifelong Knowledge Editing for Large Language Models. AAAI 2025. arXiv:2408.07413.
37. L. Berglund, M. Tong, M. Kaufmann, M. Balesni, A. C. Stickland, T. Korbak, O. Evans. The Reversal Curse: LLMs trained on "A is B" fail to learn "B is A". ICLR 2024. arXiv:2309.12288.
38. K. Kujanpää, P. Marttinen, H. Valpola, A. Ilin. Efficient Knowledge Injection in LLMs via Self-Distillation. TMLR 2025. arXiv:2412.14964.
39. A. Zweiger, J. Pari, H. Guo, E. Akyürek, Y. Kim, P. Agrawal. Self-Adapting Language Models. NeurIPS 2025. arXiv:2506.10943.
40. H. Jiang, J. Fang, N. Zhang, G. Ma, M. Wan, X. Wang, X. He, T.-S. Chua. AnyEdit: Edit Any Knowledge Encoded in Language Models. ICML 2025. arXiv:2502.05628.
41. L. Caccia et al. *Training Plug-and-Play Knowledge Modules with Deep Context Distillation*. COLM 2025. arXiv:2503.08727.
42. A. Bhargava, C. Witkowski, A. Detkov, M. Thomson. Prompt Baking. 2024. arXiv:2409.13697.
43. T. Ye, L. Dong, X. Wu, S. Huang, F. Wei. On-Policy Context Distillation for Language Models. 2026. arXiv:2602.12275, version 2.
44. Q. Luo, H. Yu, X. Li. BAdam: A Memory Efficient Full Parameter Optimization Method for Large Language Models. NeurIPS 2024. arXiv:2404.02827, version 3.
45. W. Shao et al. OmniQuant: Omnidirectionally Calibrated Quantization for Large Language Models. ICLR 2024. arXiv:2308.13137, version 3.
46. Y. Arai, Y. Ichikawa. Quantization Error Propagation: Revisiting Layer-Wise Post-Training Quantization. NeurIPS 2025. arXiv:2504.09629, version 3.
47. K. Meng, A. S. Sharma, A. Andonian, Y. Belinkov, D. Bau. Mass-Editing Memory in a Transformer. ICLR 2023. arXiv:2210.07229.
48. X. Wang, S. Lyu, Y. Gu, J. Huang, P. Lu, Y. Cui, X.-W. Chang. Beyond Hard Writes and Rigid Preservation: Soft Recursive Least-Squares for Lifelong LLM Editing. IJCAI 2026. arXiv:2601.15686.
49. J. Fang, H. Jiang, K. Wang, Y. Ma, J. Shi, X. Wang, X. He, T.-S. Chua. AlphaEdit: Null-Space Constrained Knowledge Editing for Language Models. ICLR 2025. arXiv:2410.02355.
50. F. Qi. QF: Quick Feedforward AI Model Training without Gradient Back Propagation. 2025. arXiv:2507.04300.
51. Z. Lu, D. Xu, D. Cai, Z. Li, W. Liu, F. Liu, S. Wang, M. Xu. MobiEdit: Resource-efficient Knowledge Editing for Personalized On-device LLMs. 2025. arXiv:2506.13772.
52. S. Ross, G. J. Gordon, J. A. Bagnell. A Reduction of Imitation Learning and Structured Prediction to No-Regret Online Learning (DAgger). AISTATS 2011. arXiv:1011.0686, version 3.
53. X. Wei, R. Gong, Y. Li, X. Liu, F. Yu. QDrop: Randomly Dropping Quantization for Extremely Low-bit Post-Training Quantization. ICLR 2022. arXiv:2203.05740, version 2.
54. H. Bai, J. Wu, I. King, M. Lyu. Few Shot Network Compression via Cross Distillation. AAAI 2020. arXiv:1911.09450, version 2.
55. A. Bercovich et al. Puzzle: Distillation-Based NAS for Inference-Optimized LLMs. ICML 2025. arXiv:2411.19146, version 5.
56. X. Zhang, J. Zou, K. He, J. Sun. Accelerating Very Deep Convolutional Networks for Classification and Detection. IEEE TPAMI, accepted 2015. arXiv:1505.06798, version 2.
57. Y. He, X. Zhang, J. Sun. Channel Pruning for Accelerating Very Deep Neural Networks. ICCV 2017. arXiv:1707.06168, version 2.
58. T. Li, J. Li, Z. Liu, C. Zhang. Few Sample Knowledge Distillation for Efficient Network Compression. CVPR 2020. arXiv:1812.01839, version 3.
59. J. Li, Y. Dong, Q. Lei. Greedy Output Approximation: Towards Efficient Structured Pruning for LLMs Without Retraining. 2024. arXiv:2407.19126, version 1.
60. Z. Yang, N. Band, S. Li, E. Candès, T. Hashimoto. Synthetic continued pretraining. ICLR 2025. arXiv:2409.07431.
61. J. Zhang, F. He, X. Liang, Z. Xu, H. Xu, H. Huang, S. Wu, N. Zhang. Cortex: Consolidating Context into Parametric Memory. 2026. arXiv:2610.20399.
62. M. Schröder. Calibrated Closed-Form Direct Knowledge Editing in Language Models. 2026. arXiv:2612.06650.
63. C. O'Neill, M. Jayasekara, H. Partridge. Post-Training Science for Supervised Fine-Tuning. 2026. arXiv:2609.01244.
64. J. Billa. Decomposing the Depth Profile of Fine-Tuning. 2026. arXiv:2604.17177.
65. Q. Zhao, X. Gong, X. Chen, Z. Kang, X. Li. A Layer-wise Analysis of Supervised Fine-Tuning. ACL 2026. arXiv:2604.11838.
66. Spain. Ley de Propiedad Intelectual (Real Decreto Legislativo 1/1996), article 30 and transitional provision 4. https://www.boe.es/buscar/act.php?id=BOE-A-1996-8930
67. L. Gao et al. The Pile: An 800GB Dataset of Diverse Text for Language Modeling. 2020. arXiv:2101.00027.
68. N. Carlini et al. Extracting Training Data from Large Language Models. USENIX Security 2021. arXiv:2012.07805.
69. A. F. Cooper, M. A. Lemley, A. Casasola, A. Ahmed, A. Gokaslan, A. B. Cyphert, C. De Sa, D. E. Ho, P. Liang. Extracting memorized pieces of (copyrighted) books from open-weight language models. COLM 2026. arXiv:2505.12546.
70. X. Liu, T. Sun, T. Xu, F. Wu, C. Wang, X. Wang, J. Gao. SHIELD: Evaluation and Defense Strategies for Copyright Compliance in LLM Text Generation. 2024. arXiv:2406.12975.
71. N. Carlini, D. Ippolito, M. Jagielski, K. Lee, F. Tramèr, C. Zhang. Quantifying Memorization Across Neural Language Models. 2022. arXiv:2202.07646.
72. L. D'Souza, D. Mimno. The Chatbot and the Canon: Poetry Memorization in LLMs. CHR 2023. https://ceur-ws.org/Vol-3558/paper5712.pdf
73. K. K. Chang, M. Cramer, S. Soni, D. Bamman. Speak, Memory: An Archaeology of Books Known to ChatGPT/GPT-4. EMNLP 2023. arXiv:2305.00118.
74. G. Kalhor, Y. Yaghoobzadeh. GhazalBench: Canonical Verse Access in LLMs across Persian Ghazals and Shakespearean Sonnets. 2026. arXiv:2603.09979.
