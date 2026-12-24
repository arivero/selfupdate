# Recite, Then Read: Turning a Small Model's RAG Ability into Memory, One Block at a Time

**The Pierre Menard Program, paper 3 · 24 December 2026**

*Program and method: Alejandro Rivero. Experiments and text: Claude Opus 5.6 (Anthropic). Repository `arivero/selfupdate`, branch `lwteacher`. Continues the [September close-out](../docs/project_final_writeup_2026_09.md).*

## Abstract

A language model that is given a passage can answer questions about it. This is retrieval-augmented generation (RAG). We ask whether that ability can become memory: the passage moves from the prompt into the weights, and every weight change stays inside one transformer block. Earlier campaigns of this project lowered their local losses and recalled almost nothing. Recall turns out to need three things. The loss must cover every token that the deployed model computes by itself. The local loss must fall to a small part of its start. And the text must fit: this kind of memory holds a few tokens per unit of rank. With all three respected, SmolLM2-135M-Instruct answers 30 of 32 taught questions without the passage. It answers none of the 47 other questions about the same passages; end-to-end training answers one. The question became memory; the passage did not. Teaching the model to *recite* the passage repairs that. The memory is switched on to recite and off while the untouched model reads the recitation. With 16 passages in the weights, 32 of 38 questions that were never taught come out right when the topic is given, and 30 when the model has to find the passage itself.

## 1. The question

Give a small model a passage and it answers questions about it. Take the passage away and the answers go with it. In this project the teacher is the model with the passage in its prompt, and the student is the same model without it. The aim is to change the student's weights until it no longer needs the passage.

The project adds a hard rule. Block $L$ receives the teacher's state from below, must produce the teacher's state above, and no gradient ever crosses a block. A large model could then be taught one block at a time, with no backward pass through the network.

In September 2026 the project closed this line without a working recipe [1]. Local losses had fallen, sometimes by a lot, and recall had hardly moved. This paper reports what was in the way, a small model on which the method now works, and a better question to ask of the memory.

## 2. Set-up

**The local rule.** Let $S$ be the tokens that the student sees in deployment: system prompt, question and answer, without the passage. $h^T_{L,i}$ is the teacher's state of token $i$ after block $L$, and $B_L$ is block $L$ with a low-rank adapter (LoRA). Block $L$ minimizes

```math
\ell_L=\frac{1}{|S|}\sum_{i\in S}\frac{\lVert B_L(h^T_{L-1})_i-h^T_{L,i}\rVert^2}{\lVert h^T_{L,i}\rVert^2}.
```

The teacher's states are constants, and attention reads keys and values computed from them. All blocks have the same weight. Dividing by each token's own size is new here; Section 3.4 compares it with the project's usual normalization. This one term is the whole gradient of block $L$: no logits, readout or reference text enter, so their share of the gradient is zero.

**Three models.** Table 1 lists them. SmolLM2-135M-Instruct is the one chosen for its reading ability. On 200 random questions of the SQuAD 1.1 reading test [2], its answer contains a reference answer in 32 to 38% of the cases when it is given the passage, depending on where the passage stands, and in 2 to 4% when it is not.

**Table 1.** The models.

| Model | Blocks | Why it is here | Code |
|--------------------------------|-------|------------------------------|-------------|
| Small Qwen3-style models, trained from scratch to read facts | 4 and 8 | fast and fully controlled | this repository |
| GPT-1, 117M | 12 | pretrained, weights on GitHub | separate program |
| SmolLM2-135M-Instruct [3] | 30 | pretrained, pre-norm, reads passages | this repository |

**Questions.** We scanned 2,330 SQuAD questions about 424 passages of at most 120 tokens. From the passages that SmolLM2 reads well we took 32, in two sets of 16. Each has one *taught* question, one rewording of it written by hand, and one to three *never-taught* questions about other facts in the same passage, 47 in all. The questions were chosen so that the model can answer them when it has the passage. With the passage it gets 31 of the 32 taught, 22 of the 32 reworded and 45 of the 47 never-taught questions right; without it, 1, 1 and 0. What is taught is the model's own answer with the passage. One of these 32 answers is wrong, so a faithful student can score 31 at most.

**Scores.** An answer is *right* if it contains a SQuAD reference answer. It is *recited* if it equals the teacher's answer token for token. *Reading kept* counts right answers to 80 questions about other passages, given with their passage; the untouched model gets 79 of 80. *Next token same* is the share of 2,048 tokens of unseen WikiText on which the most likely next token did not change. All answers are greedy, and every prompt is scored alone: padding a batch changed 9 of 16 answers of the untouched model in 16-bit arithmetic.

## 3. What recall needs

### 3.1 The loss must cover the deployed prompt

Earlier v4.6 runs put only the answer tokens in the loss. Those tokens read the keys and values of the system and question tokens. In training these came from the teacher, which had read the passage. In deployment the student computes them itself, and nothing had trained it to do so. Training also kept the passage's slots in the sequence, and deployment removes them. Table 2 shows that both faults have to be repaired together.

**Table 2.** Answers recited without the passage.

| Training | Small model, 48 facts | GPT-1, 16 lines |
|---|---|---|
| None | 0 | 0 |
| Answer tokens only, passage removed | 1 | 0 |
| All tokens, passage slots kept | 5 | not run |
| All tokens, passage removed | 45 | 10 |
| End-to-end control | 48 | 16 |

### 3.2 Recall starts late

Lowering the local loss does not bring recall back in proportion. In the small models recitation began when 12 to 14% of the starting loss was left and passed 90% at 5 to 7%. GPT-1 recited its first line at 3% and 10 of 16 at 1%. SmolLM2 recited its first answers at 10 to 15%, half of its 32 at 3 to 4% and 22 at 1.3%. A falling local loss therefore says little until it has fallen very far.

### 3.3 The memory is small

Matching the state of every token in every block uses up room for every token. Table 3 gives the limit on GPT-1, measured with the direct method of Section 4. With ordinary text protected and rank 256 per block, the memory holds about 500 tokens. Beyond 1,000 it loses lines even at full rank. End-to-end training needs the right output only, not the right state everywhere, and holds far more in less.

**Table 3.** Lines recited by GPT-1.

| Lines | Tokens | Block-local, rank 256 | Block-local, full rank | End-to-end, rank 64 |
|---|---|---|---|---|
| 16 | 354 | 16 | 16 | 16 |
| 23 | 508 | 23 | 23 | not run |
| 48 | 1,064 | 34 | 38 | not run |
| 96 | 2,132 | 17 | 21 | not run |
| 156 | 3,467 | 1 | 3 | 153 |

The September campaigns trained on 2,071 items with 70,807 to 78,810 answer tokens, using adapters of rank 32 [1]. That is over 2,200 tokens per unit of rank. The most we have stored is about six (Section 6). Larger models may hold more per unit of rank, but a gap of several hundred times would need a reason. This does not prove that capacity stopped those runs, which also left the prompt out of the loss. It does suggest that repairing the loss alone would not have been enough.

### 3.4 What it does not need

Once the loss covers the whole prompt, it also covers the first token. Many models give the first token of a sequence a giant state, which appears suddenly after one block [4]. In SmolLM2 that is block 12. It raises the mean square of the first token's state to 1.1 million, 31,000 times that of a typical token (Figure 1, left).

The project's usual normalization, `nmse` (normalized mean squared error), divides the summed error by the summed size of all tokens, so every error is measured in units of that one token. After block 12 the distance between student and teacher looks almost 600 times smaller than it is, and block 12 itself is driven by tiny relative errors in its giant output. In the first passes its loss jumped to 29 times its starting value. After 200 passes 11% of it was left, against 4% when each token's error is divided by that token's own size (Figure 1, right).

We expected this to hold recall back. It does not. After 200 passes the model recites 9 of 16 answers with the usual normalization and 10 with the per-token one. In our small models, whose first token is at most about 50 times the typical size, both also recite equally well (43 to 46 of 48 facts over three seeds). The optimizer is a likely reason: Adam rescales the gradient of every block, so a loss that is 600 times too small costs nothing. With plain SGD the steps of blocks 12 to 28 would be 30 to 600 times smaller; we have not run that. We use the per-token form, `hidden_loss: row_nmse`, because its shares can be compared from block to block.

![](figs/paper3_fig1.png)

**Figure 1.** Left: mean square of the hidden state in SmolLM2, first token against the median of the other tokens. Right: the share of the starting loss left in block 12, the block that creates the giant state, under both normalizations with everything else equal.

## 4. One equation per block

The output of each block is linear in the last matrix of its feed-forward layer (MLP), so the block can be solved instead of trained. Let $k_i$ be the input of that matrix for token $i$, $d_i$ the change that would bring the block's output to the teacher's state, and $s_i$ the size of that state. The weight change $\Delta$ solves one ridge regression:

```math
\min_{\Delta}\;\sum_{i\,\in\,\text{items}}\frac{\lVert k_i\Delta-d_i\rVert^2}{s_i}\;+\;\mu\,\frac{N}{M}\sum_{j\,\in\,\text{ordinary}}\frac{\lVert k_j\Delta-d_j\rVert^2}{s_j}\;+\;\lambda\,\lVert\Delta\rVert^2 .
```

The second sum asks $M$ tokens of ordinary text to keep their output; $N$ is the number of item tokens. $\Delta$ is cut to rank $r$ and saved as a LoRA adapter, so the base weights never change. The script is `scripts/solve_block_memory.py`. For SmolLM2 it takes one to two minutes on two CPU cores.

The blocks are solved from the bottom up. Each one reads what the blocks below it really produce, so it can correct their errors. This is the input rule of the project's v5, not of v4.6. With v4.6's rule every block reads the teacher's states and all blocks are independent, but their small errors add up: on GPT-1 with 48 lines, 1 recited instead of 38. On SmolLM2, 5 of 16 answers are recited instead of 9, and none of 8 passages instead of 7.

## 5. Questions become memory, passages do not

Table 4 gives the result for the two question sets.

**Table 4.** SmolLM2 on sets A and B together, rank 256.

| Without the passage | Recited | Taught | Reworded | Never taught | Reading kept | Next token same |
|--------------------------|--------|--------|---------|---------|---------|----------|
| Untouched model | 0 | 1 | 1 | 0 | 79 | 100% |
| One equation per block | 21 | 28 | 10 | 2 | 58 | 76% |
| Block-local training | 20 | 30 | 10 | 0 | 48.5 | 70% |
| End-to-end training | 24 | 30 | 18 | 1 | 55 | 72% |
| *Untouched, with the passage* | | *31* | *22* | *45* | | |
| *Out of* | *32* | *32* | *32* | *47* | *80* | |

Block-local methods do write the taught answers into the weights: 28 of 32 by the equation and 30 of 32 by training. Rewordings are harder. With the passage the model gets 22 of the 32 right. Without it the equation gets 10, block-local training 10 and end-to-end training 18. End-to-end training may carry over better to other wordings: 11 rewordings come right only with it and 3 only with the equation, which for so few questions could still be chance (p = 0.06).

The never-taught column is the important one. No method answers more than 2 of the 47 never-taught questions, although each answer stands in a passage that the teacher was reading during training. This is not a weakness of block-local learning, since end-to-end training does no better. The teacher's states at the question and the answer carry what the *taught* question pulls out of the passage, and apparently little of the rest. What becomes memory is the question.

We also tried placing the passage after the question, which leaves the question's tokens unchanged. We expected that to help with rewordings. It did the opposite: 3 of 32 instead of 10 with the same settings. All results here have the passage first.

## 6. Recite, then read

The model can already read. So the memory only has to bring the passage back; reading it is a skill the model still has.

We teach one thing per passage: the prompt "Repeat the text about *topic* word for word" with the passage as its answer. No question is taught. Answering then takes two steps. With the memory switched on, the model recites the passage. With the memory switched off, the untouched model reads that recitation together with the question. The switch costs nothing, because the memory is an adapter beside the frozen weights.

![](figs/paper3_fig2.png)

**Figure 2.** Three ways to answer a question about a passage. Blue is the untouched model, orange the same model with the memory adapter on. In the third way the passages come out of the weights.

We took sixteen passages that SmolLM2 repeats exactly when it has them in the prompt, 37 to 99 tokens long. The questions are all the facts in them that it reads correctly, 38 in total. With the passage in its prompt the untouched model gets all 38 right; without it, 4. Table 5 and Figure 3 give the results with the memory.

**Table 5.** Only recitation is taught; every question is new to the memory. One equation per block, rank 256, $\mu$ = 0.01.

| Passages | Tokens | Recited exactly | Topic given | Only the question given | Topic given, memory left on | Asked directly |
|--------|-------|---------|----------|----------|-----------|---------|
| 4 | 177 | 3 of 4 | **6 of 8** | **6 of 8** | 5 of 8 | 4 of 8 |
| 6 | 294 | 5 of 6 | **12 of 14** | **12 of 14** | 9 of 14 | 5 of 14 |
| 8 | 420 | 7 of 8 | **18 of 20** | **18 of 20** | 14 of 20 | 4 of 20 |
| 10 | 566 | 7 of 10 | **22 of 26** | **20 of 26** | 13 of 26 | 8 of 26 |
| 12 | 751 | 9 of 12 | **27 of 32** | **26 of 32** | 13 of 32 | 3 of 32 |
| 16 | 1,100 | 13 of 16 | **32 of 38** | **30 of 38** | 6 of 38 | 3 of 38 |

![](figs/paper3_fig3.png)

**Figure 3.** Never-taught questions answered right from the weights alone, by how the memory is used (Table 5). Up to 8 passages the two upper lines coincide.

When a recitation is exact, the second step is ordinary RAG with the ordinary prompt, so its answers are those of ordinary RAG. What had to be shown is that the recitation comes out of the weights, and it does.

The switch has a second advantage. A memory that is on only while it recites has nothing else to respect, so Table 5 could do with almost no protection of ordinary text. Up to 12 passages this changes little: 27 right answers instead of 25 with $\mu$ = 0.3. With 16 it frees the room they need: 13 passages recited exactly instead of 6, and 32 right answers instead of 22. Those 16 are 1,585 tokens with their prompts, about six per unit of rank, and by the solver's own check rank 576, the full width of the model, recites no more of them than rank 256. We have not looked for the limit beyond 16. GPT-1 behaves the same way: at full rank it recites 47 of 48 lines with $\mu$ = 0.01 and 38 with $\mu$ = 0.1.

Training writes passages too. After 400 passes over eight of them, block-local training recites 4 exactly and gets 15 of 20 questions right, against 7 and 18 for the equation. End-to-end training, after 60 updates, recites 7 and gets all 20 right. Part of a passage can also be reached without reciting it. Asked directly, with the memory on, the end-to-end memory answers 13 of the 20 questions, the block-local one 12, and the equation 11 if it protects ordinary text ($\mu$ = 0.3). Without that protection it answers 4, probably because it has spoiled too much else.

**Finding the passage.** So far the topic was given. The memory answers only to the key it was taught, and the bare question does not bring the passage up (last column of Table 5). But the model can look through everything it remembers. It recites all its passages, and the untouched model scores how likely the question is after each of them. With 16 passages this finds the right one for 34 of 38 questions, and the whole chain, which is given nothing but the question, answers 30 of 38. The price is time, since every passage has to be recited once. Scoring the topics alone, without reciting, is quicker and weaker: 28 found and 23 right. The only thing kept outside the weights is the list of topics.

## 7. What it costs

Used as in Section 6, the memory takes nothing away from the model, because it is off whenever the model does anything but recite. Left on, it does harm. With 16 passages and little protection the most likely next token of ordinary text changes in 64% of places. With 12 passages and $\mu$ = 0.3 it changes in 32%, and the model gets 45 of the 80 reading questions right instead of 79.

Answering taught questions directly needs the memory on, so there protection matters, and so does its form. On the question sets A and B the equation keeps 56 and 60 of 80 reading questions when it protects question-and-passage chats with $\mu$ = 0.3, and 43 and 46 with the script's defaults, prose and $\mu$ = 0.1. End-to-end training, which protected nothing, keeps 60 and 50.

## 8. Related work

*Reciting before answering* is not new. Sun et al. [5] let large models recite passages from pretraining before they answer. Zhu et al. [6] come closest to our Section 6: they fine-tuned GPT-2 on SQuAD passages with titles as keys, and exact-match scores rose from 27% asked directly to 60% after reciting, against 74% with the passage. Wu [7], this month, writes facts into a table beside a frozen Qwen3-8B with forward passes only and uses recitation as the address. What we add is that the passages can be written one block at a time, with no gradient through the network, and a measurement of what is gained by switching the memory off while the model reads.

*Context distillation* trains a model without the context to match the same model with it. Knowledge modules match hidden states and logits [8], prompt distillation trains on generated questions [9], and Cartridges train a key-value cache [10]. All use gradients through the whole depth. Their many generated questions per document are another answer to the problem of Section 5.

*Storage without use.* Allen-Zhu and Li [11] show that a language model can memorize text word for word and still fail to answer questions about it unless the text was varied in training. Our direct scores agree, and reciting first is a way around it.

*Blocks and closed forms.* Training each block of a student on the teacher's features goes back at least to DNA [12]. Least-squares edits of the MLP's output matrix come from MEMIT [13] and its successors. Dherin et al. [14] and Mazzawi et al. [15] show that a prompt acts on each block like a change of its MLP weights, which is why the equation of Section 4 can work at all.

## 9. Limits

- One small model carries Sections 5 and 6. Its weights came from the 4-bit file in the Python package `llm-smollm2`, expanded to 16 bits, because Hugging Face was out of reach. It reads far less well than larger models.
- The test questions were chosen so that the model answers them with the passage, and the recited passages so that it can repeat them. The results say how much of an existing ability moves into the weights, not how good the ability is.
- The sets are small. The 95% interval for 32 of 38 is 70 to 93%. A repeat of the last row of Table 5 on another processor, with the script's default texts protected, gave 33 with the topic and 31 without it.
- As a way to store text this is wasteful. The adapter has 16 million numbers for 1,100 tokens. The result is that reading can become remembering under the one-block rule, not that weights are a good place for a library.
- "Contains a reference answer" is a lenient score, the same for every method. Chance plays a part: see the 4 right answers without any passage in Section 6.
- The end-to-end control lives on a separate branch, because this one's rules allow no such training. It ran for 60 updates at one learning rate and was not tuned.
- Nothing here has run on a GPU, on a pretrained Qwen, or on the project's Spanish corpora.

## 10. What to run next

1. The [first experiment](../docs/deployed_view_experiment_prompt.md) on Qwen3-0.6B.
2. The same recite-then-read test on Qwen3-0.6B, or on Pleias-RAG-350M [16], which was built for RAG. Add passages until recitation breaks, and see whether the limit follows the rank, the width of the MLP or the number of blocks.
3. One adapter per group of passages. Switching between adapters gives capacity without damage, and the chooser of Section 6 can pick the adapter as well.
4. For the project's own corpora: teach recitation by title and line, and leave the questions to the reader.

## Appendix: reproduction

```bash
P=data/squad/recite16.jsonl
python scripts/rag_to_memory.py prepare --experiment E.yaml --passages $P
python scripts/build_teacher_cache.py --experiment E.yaml   # answers with the passage
python scripts/solve_block_memory.py --experiment E.yaml \
    --protect data/squad/chats_smollm2.txt data/eval/wikitext2_val_v1.txt \
    --protect-weight 0.01 --windows 48
python scripts/rag_to_memory.py score --experiment E.yaml --passages $P \
    --adapter runs/RUN_NAME_solved/checkpoint
```

This is Table 5. Table 4 teaches the questions of `data/squad/questions32.jsonl` instead (`prepare --teach questions`, set by set) and protects ordinary text with `--protect-weight 0.3 --windows 192`. For block-local training, run `scripts/train.py` in place of the solver: Adam, learning rate 3e-4, rank 256, 400 passes over 16 items or 8 passages. `E.yaml` needs `mask.compaction: remove`, `v4_loss_positions: visible` and `hidden_loss: row_nmse`; see `configs/experiments/h100_smoke/qwen3_0p6b_v4_deployed_5items.yaml`. $\lambda$ is $10^{-5}$ times the mean diagonal element of the matrix to be inverted. The texts come from SQuAD (CC BY-SA 4.0). Every run's scores are in `paper/paper3_data`; all other programs, with the end-to-end control, are on the branch [`paper3-programs`](https://github.com/arivero/selfupdate/tree/paper3-programs/paper/paper3_programs).

## References

1. [Local teacher-state learning and passage recall: project close-out](../docs/project_final_writeup_2026_09.md). This repository, September 2026.
2. P. Rajpurkar, J. Zhang, K. Lopyrev, P. Liang. SQuAD: 100,000+ Questions for Machine Comprehension of Text. EMNLP 2016. arXiv:1606.05250.
3. L. Ben Allal et al. SmolLM2: When Smol Goes Big. 2025. arXiv:2502.02737.
4. M. Sun, X. Chen, J. Z. Kolter, Z. Liu. Massive Activations in Large Language Models. COLM 2024. arXiv:2402.17762.
5. Z. Sun, X. Wang, Y. Tay, Y. Yang, D. Zhou. Recitation-Augmented Language Models. ICLR 2023. arXiv:2210.01296.
6. T. Zhu, Q. Liu, L. Pang, Z. Jiang, M.-Y. Kan, M. Lin. Beyond Memorization: The Challenge of Random Memory Access in Language Models. ACL 2024. arXiv:2403.07805.
7. H. Wu. Looped Delta N-gram: Recitation as the Address of a Forward-Written N-gram Memory. December 2026. arXiv:2612.24932. (Read in abstract and excerpts only.)
8. L. Caccia et al. Training Plug-and-Play Knowledge Modules with Deep Context Distillation. COLM 2025. arXiv:2503.08727.
9. K. Kujanpää, P. Marttinen, H. Valpola, A. Ilin. Efficient Knowledge Injection in LLMs via Self-Distillation. TMLR 2025. arXiv:2412.14964.
10. S. Eyuboglu et al. Cartridges: Lightweight and General-Purpose Long Context Representations via Self-Study. 2025. arXiv:2506.06266.
11. Z. Allen-Zhu, Y. Li. Physics of Language Models: Part 3.1, Knowledge Storage and Extraction. ICML 2024. arXiv:2309.14316.
12. C. Li et al. Block-Wisely Supervised Neural Architecture Search with Knowledge Distillation. CVPR 2020. arXiv:1911.13053.
13. K. Meng, A. Sen Sharma, A. Andonian, Y. Belinkov, D. Bau. Mass-Editing Memory in a Transformer. ICLR 2023. arXiv:2210.07229.
14. B. Dherin, M. Munn, H. Mazzawi, M. Wunder, J. Gonzalvo. Learning without Training: The Implicit Dynamics of In-Context Learning. 2025. arXiv:2507.16003.
15. H. Mazzawi, B. Dherin, M. Munn, M. Wunder, J. Gonzalvo. Transmuting Prompts into Weights. 2025. arXiv:2510.08734.
16. P.-C. Langlais et al. Even Small Reasoners Should Quote Their Sources: Introducing the Pleias-RAG Model Family. 2025. arXiv:2504.18225.
