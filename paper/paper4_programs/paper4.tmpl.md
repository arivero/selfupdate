# How Much Fits: Depth, Many Memories, and a Chapter of Don Quijote

**The Pierre Menard Program, paper 4 · 24 December 2026**

*Program and method: Alejandro Rivero. Experiments and text: Claude Opus 5.6 (Anthropic). Repository `arivero/selfupdate`. Continues [paper 3](paper3_recite_then_read.md).*

## Abstract

Paper 3 moved passages from the prompt of a small model into its weights, with every weight change confined to one transformer block. One memory held 16 short passages. Here we measure what limits a memory and how to get past the limit. With better keys and a better teacher, the same memory in SmolLM2-135M recites 32 passages ({t32} tokens) word for word. Half of the MLP units hold half as much text. Yet GPT-1, with twice as many units per block, holds less, apparently because it has 12 blocks and SmolLM2 has 30. In two small models that differ only in depth, 8 blocks hold {ratio} times as many facts as 4. Depth pays because each block can repair errors from the blocks below, so blocks must be taught on what the blocks below them really produce. Past the limit, several memories work, with one switched on at a time: twelve of them recite {lib_ok} of {lib_n} passages word for word, and the right one is always found, because a memory recognizes the requests that it was taught. While a memory is on, the model can do nothing else: it answers none of {ab_r} questions about a passage in its prompt. Switched off, it is the same model bit for bit, and a rule on the likelihood of the request kept every memory off for all of {sw_n} ordinary requests. Two memories recite chapter IX of *Don Quijote*, 1,978 words, without one error and from a single request. Two things still fail. A question that was never taught does not call up its passage, and a line number is a poor key.

## 1. Three open ends

Paper 3 [1] ended with a method called *recite, then read*. A memory is switched on and the model recites a passage from its weights. The memory is switched off and the untouched model reads the recitation and answers. Three things were left open. One memory held 16 passages, and we did not know what set that limit. A larger collection would need several memories, and nobody had tried to choose among them. And the text was English encyclopedia prose, while this project is about Machado and Cervantes.

## 2. Set-up

**Law.** The teacher is the model with the text in its prompt. The student is the same model without it. For every block $L$ and every token that the student sees, the student's state after the block should equal the teacher's state $h^T_L$. No gradient passes from one block to another.

**Equation.** As in paper 3, one ridge regression per block solves this directly. It changes only the matrix that writes the MLP's output. With $k_i$ the activations of the MLP units at token $i$ and $h_i$ the block's present output, the change $D_L$ minimizes

```math
\sum_i \frac{\lVert h_i + k_i D_L - h^T_{L,i} \rVert^2}{\lVert h^T_{L,i} \rVert^2} + \lambda \lVert D_L \rVert^2 .
```

Blocks are solved from the bottom up, and each one reads what the corrected blocks below it really produce. This is the input rule of the repository's v5 trainer. The rule of v4.6 feeds every block the teacher's state instead; Section 3.3 compares the two. Each output number of a block has as many unknowns as the MLP has units: 1,536 in SmolLM2, 3,072 in GPT-1.

**No protection.** Paper 3 added ordinary text to the equation so that the memory would disturb it less. A memory that is on only while it recites can do without, and we leave ordinary text out to measure the room for text alone. Sections 3.5 and 5 show what that costs.

**Arithmetic.** Everything is solved and recited in 32-bit arithmetic, except where Sections 3.5 and 7 say otherwise.

**A better teacher.** SmolLM2 is not a perfect copier. With the text once in its prompt, its first choice is right for {c1} of the tokens of our English passages. After it has seen the same request answered three times, that becomes {c3} ({q3} for Cervantes). The student never sees these finished recitations. We use only passages that this teacher copies without an error: {nright} of 420 SQuAD passages of up to 120 tokens [2].

**Better keys.** The request is the key of a text. We first tried numbers: "Repeat text 12 word for word." This fails. With all units and 16 passages, {k_num} came out right ({k_num64} at rank 64), against {k_first} with the first five words of the passage as key and {k_quest} with a question about it. The numbered requests differ in a digit or two, so the rest of the request and the first words of the answer look nearly the same to the MLP. We use the first words from here on. For a text in several parts, the key is the last eight words of the part before (Section 7).

**Score.** A passage counts as recited when every token, including the end mark, is the model's first choice after the right tokens before it. Greedy generation then gives the passage word for word. Sections 4 to 7 use real greedy generation.

## 3. What limits one memory

### 3.1 Units

Figure 1 (left) and Table 1 give the passages recited as the text grows. We also solved the equation with a random half and a random quarter of the MLP units. Half of the units hold half of the text, and a quarter holds a quarter, along the whole curve: at about four tokens of text per unit, the share of right tokens is {f16q}, {f32h} and {f64f} for a quarter, half and all of the units.

![](figs/paper4_fig1.png)

**Figure 1.** Items recited word for word by one memory, solved with the equation. Left: SmolLM2 with all, half or a quarter of its MLP units. Middle: the same invented lines of verse in two models. Right: two small models of equal width; solid lines, blocks read what the blocks below produce; dashed lines, blocks were taught on the teacher's states.

**Table 1.** Passages recited word for word by one memory in SmolLM2. Where some fail, the share of right tokens is added.

{table1}

Rank is not the limit. Rank 128 holds 32 passages as well as the full matrix does, and even rank 64 holds 16. Paper 3 (Section 3.3) said that such a memory stores a few tokens per unit of rank. With distinct keys and the better teacher it stores {rank64} at rank 64 without an error.

### 3.2 Depth

We expected GPT-1 to hold twice as much as SmolLM2, since its MLP is twice as wide. It does not. Both models were taught the same invented lines, such as "{line}" GPT-1 recites {g300} of 300 and {g400} of 400; SmolLM2 recites {s300} and {s400}. SmolLM2 has fewer units per block but 30 blocks instead of 12. Units times blocks gives 36,864 for GPT-1 and 46,080 for SmolLM2, a ratio of 0.80. GPT-1 recites half of its lines at about 330 lines and SmolLM2 at a little over 400, which is close to that ratio. Two models are not enough to call this a law.

A cleaner test uses two small models from paper 3's programs that differ only in depth. Both have 256 MLP units per block and were trained alike to read facts from a passage. With the same equation, 4 blocks hold about {d4} facts (half of them recited) and 8 blocks about {d8}.

The explanation is simple. Beyond the limit a block cannot meet its equation, and an error stays. The next block sees that error in its input, and its own equation corrects a part of it. More blocks mean more corrections. In SmolLM2 we solved the equation in every second block only, evenly from the first to the last. At 32 passages this still recites {e32}, while half of the units in every block recite {h32}.

### 3.3 What the blocks read

This only works if a block is taught on the errors that it will meet. With the v4.6 rule each block is solved on the teacher's perfect states. In the small models 8 blocks then hold hardly more than 4 (dashed lines, {t50} facts). In SmolLM2 this version of the equation recites 0 of 8 passages. With the v5 rule it recites 32 of 32 (rank 256).

### 3.4 Training instead of the equation

The equation changes one matrix per block. The project trains LoRA adapters on all seven. We trained the two small models that way (rank 32, Adam, {upd}), again with no gradient between blocks. Table 2 shows the result, with ordinary end-to-end training for comparison.

**Table 2.** Facts recited after training all seven matrices of every block, and by the equation. End-to-end training is the comparison, not a method of this project.

{table2}

{train_text}

### 3.5 Protection and rounding

A memory solved without ordinary text is tuned to the last digit. We ran the same model with 16-bit instead of 32-bit numbers and gave it the memory that had been solved in 32 bits. Table 3 shows the first half of chapter IX (Section 7) after that change.

**Table 3.** Parts of chapter IX recited by one memory solved in 32-bit arithmetic, out of 23.

{table_r}

The share of right tokens in 16 bits is still {r16} without protection, but hardly any part survives whole. A stronger ridge helps and costs parts in the original arithmetic. Ordinary text with weight 0.01 helps more and costs nothing: at 32 passages all 32 are still recited.

Protection does not make a memory harmless. That is the subject of Section 5.

## 4. Many memories, one on at a time

The {nright} passages hold {lib_tok} tokens, twelve times what one memory takes. We put 32 passages into each of twelve memories of rank 256. Only one is switched on at a time.

**Table 4.** The library of twelve memories: {lib_n} passages, {lib_tok} tokens. The questions are {nq} SQuAD questions drawn at random from those that the model answered in an earlier run with the passage in its prompt.

{table3}

**Reciting.** {lib_ok} of {lib_n} passages come out word for word, and 98.5% of all words are right. In the other 22 a wrong word often derails what follows it.

**Choosing the memory.** No table of contents is needed. At first every memory began the recitation, and we believed the one that was surest of its first twelve tokens. That is the right one for {whose1} of {lib_n} passages. But a wrong memory can begin one of its own texts with great confidence, and in a chain (Section 7) this happened once. A better rule needs no recitation at all: switch on the memory under which the request itself is most likely. The teacher had seen that request three times before it answered, so the right memory expects every word of it. This picks the right memory for all {lib_n} passages, after one pass per memory over a request of about 30 tokens.

**Finding the passage.** {find_text}

## 5. What is left of the model

Do the memories lie beside the model's abilities, or do they overwrite them? We asked for things that the model could do before: {ab_r} questions about a passage in its prompt, {ab_k} facts that it knows (capitals, colors, who wrote what), and {ab_c} sentences to copy. The items were chosen so that the untouched model gets every one right. We also took ordinary prose that is in no equation and compared the most likely next word.

**Off.** After all twelve memories had been switched on and off, every weight of the model was the same bit for bit, and so was every output. The model itself has not been touched.

**On.** Table 5 shows what remains while one memory is on.

**Table 5.** Tests that the untouched model passes, repeated with one memory on. The equation had 384 windows of 128 tokens of ordinary text, with the weight given.

{table_a}

Without ordinary text in the equation nothing remains. Asked for the capital of France, the model says "{paris}" The memory pushes the MLPs as hard on ordinary prose as on its own requests ({pp} and {pr} of their normal output), so it does not sit in an unused corner of the network. Ordinary text in the equation buys abilities back and pays with recitation. No setting kept both, not even for 8 short passages. This is not peculiar to block-local learning: an adapter trained end to end on the same 8 passages does about the same harm. In a model of this size we found no free room.

**Switching without being told.** So a memory must be on only when it is wanted, and the likelihood of the request can decide that too. A memory goes on if it finds the request more likely than the untouched model does, and if its log-probability is at least {lim} per token. This limit was set on the requests of six memories. The other six then came on, each for its own text, at {sw_t} of their 174 requests. None of {sw_n} ordinary requests switched a memory on: 250 SQuAD questions, 134 questions about facts, 100 sentences to copy, 60 everyday requests in several languages, and 100 questions with a passage already in the prompt. All of these go to the untouched model, so its abilities stay whole. The weak spot is a request in the taught form for a text that no memory holds. {sw_u} of 54 of those switched a memory on, and what is then recited is wrong. Without the limit it was {sw_u1} of 54.

## 6. A new question does not call up the text

It would be better if the question itself called up the passage. We taught 32 passages, 16 per memory, with their first words as key. We then added taught questions as further keys: the same request, "Repeat the text that answers this question word for word", with one, two or four SQuAD questions per passage. With these keys only the first 16 tokens of the passage were taught. One more question per passage was held out.

**Table 6.** Which text the memory begins, out of 32 passages.

{table4}

A taught question always starts the right passage, although the passage then comes out whole for only {te} of 32, since its later tokens were not taught with that key. A new question starts the right passage for {n4} of 32, even with four taught questions, and {o4} times it starts a wrong passage. The memory answers to its keys, not to their meaning. This agrees with paper 3, where reworded questions failed too. Finding by meaning remains the job of the untouched model.

## 7. Chapter IX

In Borges's story [6], Pierre Menard writes chapters IX and XXXVIII of the first part of *Don Quijote*, and a fragment of chapter XXII. We took chapter IX from the repository's copy (Project Gutenberg 2000): 1,978 words, {q_tok} tokens. A program cut it into 45 parts of 20 to 56 words, at the end of a sentence where possible. The first part answers "Recita el capítulo IX del «Quijote» desde el principio." Every later part answers "¿Cómo sigue el «Quijote» después de «…»?" with the last eight words of the part before. The last answer is "Fin del capítulo."

So the recitation is a chain. The model says a part, its last eight words become the next request, and so on until it says that the chapter has ended.

**Table 7.** Chapter IX recited from one request.

{table5}

With one memory, 99.5% of the tokens are right, and that is not enough: the chain takes a wrong turn after a slip and never returns. With two memories the whole chapter comes out identical to the source. The change from the first memory to the second also comes at the right place, by the rules of Section 4. This is a piece of what it says, in a passage that Borges quotes:

> … la verdad, cuya madre es la historia, émula del tiempo, depósito de las acciones, testigo de lo pasado, ejemplo y aviso de lo presente, advertencia de lo por venir.

{repo_text}

## 8. What to do with this in the repository

1. **Teach blocks on their real inputs** (the v5 rule), above all when the text is long. The gain grows with depth.
2. **Give every item a key made of words**, not a line number, and show the teacher three finished recitations.
3. **Keep a little ordinary text in the equation** (weight 0.01), and solve and recite in the same arithmetic.
4. **Keep each memory below its limit and use several.** Where a chain is recited, every token has to be right.
5. **Never merge a memory into the weights, and never leave it on.** Switch it by the rule of Section 5.
6. **Try a larger model.** If units times blocks sets the scale, one memory should hold about {qw06} tokens in Qwen3-0.6B, {qw17} in Qwen3-1.7B and {qw4} in Qwen3-4B, against {t32} here. This is a guess from two models, and the first thing to test on the GPU machine. A larger model may also have the free room that this one lacks; the solver prints how much ordinary text a memory changes. Machado's *La tierra de Alvargonzález* has about 7,800 tokens in SmolLM2's vocabulary.

{script_text}

## 9. Related work

Parametric RAG [3] stores each document in its own LoRA adapter and merges the adapters that a retriever selects; the adapters are trained end to end, and the retriever works on the documents' text. A later variant learns a router that picks the adapters [7]. Here the changes are local to a block, and nothing is trained to pick the memory: the one that finds the request most likely is used. Pletenev et al. [4] measure how many facts a LoRA adapter takes before the model suffers. Allen-Zhu and Li [5] find that language models trained end to end can store about 2 bits of knowledge per parameter. Our memory of 32 passages holds {bits} bits of text (the untouched model needs {bpt} bits per token) in 16 million numbers, less than a thousandth of a bit per number. The equation asks every block to reproduce a state of 576 numbers for every token. That is the price of learning without a signal from the output.

## 10. Limits

- All recitations were made in 32-bit arithmetic. In 16 bits the chain of Section 7 broke in its second part.
- The tests of Section 5 are small, and each setting was solved once.
- Two pretrained models and two very small ones, and mostly one run per number. The training comparison was made only on the small models.
- The memories are far larger than the text. One memory of rank 256 has 16 million numbers, for about 3,000 tokens. Ordinary RAG keeps the same text in 14 kilobytes.
- We chose passages that the teacher copies without an error. Another {nout} of 420 did not qualify.
- Finding needs all passages recited once, so it does not save the cost of a search over the text.
- Nothing here shows understanding. The model repeats, and the untouched model reads.

## Appendix: programs

{appendix}

## References

1. [Recite, Then Read](paper3_recite_then_read.md). This repository, December 2026.
2. P. Rajpurkar, J. Zhang, K. Lopyrev, P. Liang. SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP 2016. arXiv:1606.05250.
3. W. Su et al. Parametric Retrieval Augmented Generation. SIGIR 2025. arXiv:2501.15915.
4. S. Pletenev et al. How Much Knowledge Can You Pack into a LoRA Adapter without Harming LLM? Findings of NAACL 2025. arXiv:2502.14502.
5. Z. Allen-Zhu, Y. Li. Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws. ICLR 2025. arXiv:2404.05405.
6. J. L. Borges. Pierre Menard, autor del Quijote. Sur, 1939.
7. Parametric Retrieval-Augmented Generation using Latent Routing of LoRA Adapters. 2025. arXiv:2511.17044. (Read in abstract only.)
