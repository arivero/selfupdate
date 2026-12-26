# Related work — comparison with other distillation repos/libraries

Companion to [`related_work_zo_and_distilllens.md`](https://github.com/arivero/selfupdate/blob/5d2d8a6c4b10b931980f34ff347689e970ba3a8e/docs/related_work_zo_and_distilllens.md)
(which covers zeroth-order fine-tuning and the DistillLens paper; it left the
branch on 23 July 2026 and is linked here from its history). This note
places `selfupdate`'s v4.6 layerwise protocol relative to several external
distillation tools and frameworks, as requested in
[arivero/selfupdate#1](https://github.com/arivero/selfupdate/issues/1).

Scope note: these are brief orientation summaries from public
descriptions/READMEs, not exhaustive audits of each project's source. Anyone
using this note to argue novelty in `paper/paper1` should re-verify claims
against the current state of each project before citing them.

---

## 1. DistillKit

A toolkit for hidden-state and logit distillation between Hugging Face
models, aimed at practitioners who want a turnkey CLI/config-driven recipe
(teacher logits or intermediate features -> student loss) rather than a
research framework.

**How it differs from this branch:**
- Its typical recipes optimize a **global, end-to-end student objective**
  (final-logit KL and/or a small number of feature-matching layers), not a
  **per-block, gradient-isolated** loss applied uniformly across every layer.
- It does not enforce a **Frozen-Vocabulary Principle**: the student's
  embedding/LM head are ordinarily part of the trained model.
- It is task/checkpoint oriented (produce a smaller deployable student), not
  aimed at studying *where in depth* behavior is being learned or at forward
  (layer-by-layer, non-backprop-through-the-whole-network) training dynamics.

## 2. DistillFlow

A multi-strategy distillation framework that supports combining several KD
recipes (response-based, feature-based, relation-based) in one pipeline,
generally oriented at flexibility/composability of losses rather than
enforcing one structural law.

**How it differs from this branch:**
- selfupdate is deliberately **not** multi-strategy: `train/validate.py`
  rejects any non-v4 (non-block-local, non-teacher-forced) configuration.
  Composability is treated as a confound (see `CLAUDE.md`'s "Config DEFAULTS
  are experiment variables" lesson), not a feature to expose.
- Feature-based terms in general multi-strategy frameworks are usually *added
  on top of* an end-to-end trainable student; here the block-local hidden
  match **is** the entire training signal — there is no additional
  final-logit/task loss contributing gradient.

## 3. Hugging Face TRL distillation workflows (online teacher/student)

TRL's online distillation trainers run teacher and student together at
training time (rather than from a precomputed cache) and typically optimize a
KL divergence between student and teacher **next-token distributions**
(GKD-style on-policy or off-policy), i.e., a **behavioral/logit-space**
objective, generation- or completion-level.

**How it relates:**
- selfupdate's `train.online_teacher: true` mode (`runtime.py`/`online_v4.py`)
  is the same "no precomputed cache" idea operationally, but the *loss* is a
  different kind: TRL's online recipes match final output distributions;
  selfupdate matches **intermediate teacher hidden states block-by-block**,
  with the final-logit KL (`KL-eval-loss`) demoted to an eval-only metric with
  structurally zero optimizer weight (see "Publication-Critical Constraints"
  in `CLAUDE.md`). This is the sharpest single point of contrast with TRL: TRL
  makes the behavioral KL the objective; selfupdate forbids exactly that as a
  training target on this branch.

## 4. NVIDIA NeMo distillation pipelines

NeMo's distillation tooling (built on Megatron-Core) targets
**production-scale** logit/hidden-state KD for large, sharded models, with
strong support for tensor/pipeline-parallel teacher-student setups.

**How it relates:**
- Architecturally closest in *spirit* to selfupdate's PPP (independent
  block-owner processes) on the Hardware Ladder's upper rungs — both need to
  keep a large teacher and student resident under parallelism. The difference
  is the training law, not the parallelism mechanics: NeMo's recipes
  generally still optimize an end-to-end (or few-layer) student loss with a
  standard trainable embedding/head, whereas selfupdate's PPP workers each own
  a **disjoint, frozen-input/frozen-target block range** with no cross-block
  training graph and a frozen vocabulary at both ends.
- NeMo is a production/scale-first framework; selfupdate is presently a
  research protocol (0.6B-397B "Hardware Ladder", see `CLAUDE.md`) whose
  claims are about *locality* of learning, not deployment throughput.

## 5. Progressive blockwise KD and task-aware layerwise distillation (TED)

TED ("Task-aware layEr-wise Distillation") and related progressive/blockwise
KD methods train student layers to match teacher layers progressively (often
layer-by-layer or stage-by-stage), which is the closest published family to
this branch's "layerwise" name.

**How it differs from this branch — the naming trap to avoid:**
- Published progressive/blockwise KD methods commonly (a) train a
  **narrower/shallower student architecture** (a genuine model-compression
  setting, not same-width block replacement), (b) mix a **task loss**
  (downstream label supervision, filtered through TED's task-aware
  projections) with the layer-matching loss, and/or (c) allow later-stage
  losses to backprop through **already-trained earlier layers**, i.e. the
  network is not strictly gradient-isolated block-by-block once training
  reaches later stages.
- selfupdate's structural law is narrower and stricter: same-width blocks,
  **only teacher-sourced** targets (no task/reference-text loss — see the
  "Historical training-target law" section of `CLAUDE.md`), and **hard
  gradient isolation** per block (or per sliding k-connected window) — a
  later block's loss never contributes gradient to an earlier block's
  weights. "Layerwise" in selfupdate specifically means this isolation
  property; it should not be read as a synonym for progressive/blockwise KD
  in general, and any comparison to TED-style methods should call out
  whether their student is narrower (compression) rather than same-width
  (this branch's setting is same-width, i.e., not compression).

## 6. ktransformers (kvcache-ai/ktransformers)

[ktransformers](https://github.com/kvcache-ai/ktransformers) is an inference
optimization framework (heterogeneous CPU/GPU offload, custom kernels,
quantization) for serving large/MoE models efficiently. It is not a
distillation or training framework.

**How it relates:**
- Not directly comparable on training methodology; it is relevant only as a
  potential **inference-side** tool for serving/evaluating large teacher (or
  merged student) checkpoints cheaply on constrained hardware — adjacent to
  this branch's MoE/122B+ "Hardware Ladder" rung and Don Quijote-scale
  evaluation, not to the block-local training law itself. Any future
  integration would be about cheaper eval/generation, not about the
  layerwise objective.

## 7. Closed-form factual storage and measured capacity

Assessment for [issue #3](https://github.com/arivero/selfupdate/issues/3),
December 2026, read from the papers and the blog page. Unreviewed.

**Verdict.** The decoding margin transfers: it gives a recall reading for one
block and a way to test that reading under a changed key. The capacity theorem
stays a statement about constructed one-layer models, and this corpus is far
below any capacity limit. The closed-form write would need a different training
law. Garcia et al. recall single tokens. Morris et al. come closest to
recitation, with greedy extraction of 64-token texts from small models trained
end to end. None of the papers covers a student trained block by block.

### Bibliography

| Work | Kind and task | Embedding assumptions | Metric | Scope |
|---|---|---|---|---|
| R. Garcia, J. Liu, R. Junkins, S. Eyuboglu, A. Rudra, C. Ré, *MLPs are Hebbians*, [arXiv:2607.10034v1](https://arxiv.org/abs/2607.10034), and the [authors' page](https://hazyresearch.stanford.edu/blog/2026-07-22-mlps-are-hebbians) | Constructive theorem. $F$ key–value pairs are written into a gated MLP in closed form. The block task recalls one token after one key among junk tokens. | $W=\Theta(F\log F)$ parameters for independent uniform unit keys and values. Other geometries multiply the rate by crowding and alignment penalties. | Smallest decoding margin over facts and competitors; smallest width with 100% recall | One layer, one head, frozen embeddings, random bilinear features |
| Z. Allen-Zhu, Y. Li, *Knowledge Capacity Scaling Laws*, [arXiv:2404.05405v1](https://arxiv.org/abs/2404.05405) | Measurement. Models trained from scratch on synthetic (name, attribute, value) biographies. | None; embeddings are learned | Bits per parameter, from a proved lower bound evaluated on the name and value losses | 1M to 0.5B parameters. About 2 bits per parameter after 1000 exposures per fact, at least 1 after 100 |
| J. X. Morris et al., *How much do language models memorize?*, [arXiv:2505.24832v3](https://arxiv.org/abs/2505.24832) | Measurement. Models trained from scratch on uniform random tokens, and on web text. | None | Code length saved relative to a reference model, summed over training sequences | 0.1M to 20M parameters for capacity. 3.5 bits per parameter in bfloat16, 3.8 in float32, on random tokens |

Two neighbours, known here from their abstracts only.
[Nichani, Lee and Bietti](https://arxiv.org/abs/2412.06538) gave the earlier
construction that Garcia et al. improve; a one-layer transformer can keep the
facts in its attention value matrices or in its MLP.
[Geva et al.](https://arxiv.org/abs/2012.14913) describe feed-forward layers as
key–value memories whose output later layers refine through residual
connections.

### Where the sources qualify the page and the closure plan

- **Noise threshold.** The page quotes a tolerated key error of
  $\sqrt{d/(F\log F)}$. Theorem 5.2 and Corollary B.65 also require a clean
  margin above a constant $c_0$ and divide the tolerance by the Lipschitz
  constant of the kernel. The formal statement covers isotropic keys and
  values, and its constants are not evaluated. It gives a scaling and no
  numerical threshold for teacher-to-student drift. In the authors' one-head
  runs the measured noise is comparable to the unit key norm (Figure 3A).
- **Local readout.** The capacity result for blocks removes the residual
  connection after attention and fixes the value and output projections to the
  identity (Appendix A.4.3). The Qwen3-0.6B test keeps the residual and uses
  states captured at layer 14 as keys and MLP outputs as values. Its criterion
  is training accuracy, which the paper says cannot separate storage in the MLP
  from memorization by attention. A pretrained block has both residuals and
  later blocks behind it. At the last block the MLP margin against one
  competitor is one additive term of the deployed margin, up to a positive
  scale. At interior blocks it is a lens-type reading.
- **Location.** Allen-Zhu and Li find the same capacity after 1000 exposures
  with every MLP layer removed, and conclude that attention stores knowledge
  too. In v4.6 the frozen K/V give the key and value adapters of attention
  blocks no gradient. New associations can enter an attention block only
  through its query and output projections and its MLP.
- **Meaning of the bits.** The page extends both capacities to large language
  models; they were measured on models of at most 0.5B parameters. Both count
  information, and recall by a prompt is a separate property. With one fixed text per person the same models
  keep nearly the same capacity while question answering extracts almost
  nothing (Allen-Zhu and Li, Appendix A.3, citing their earlier paper). The
  literary passages here also have a single wording. Morris et al. extract
  every training text from a 32-token prefix when the training set is very
  small, and at the rate of unseen texts when it is large.

**Capacity is ample here.** The two source texts used by v6
(`data/poem/raw.txt`, `data/quijote/raw_ch4.txt`) hold at most 0.56 million
bits. The v6 Qwen adapter has 233 million parameters, over 400 parameters per
bit. The measured rates come from training whole models from scratch, so
applying them to an adapter is an extrapolation, with a margin of several
hundred. This suggests that the difficulty lies in writing the content locally
and in addressing it from a deployment prefix.

### One association in v4.6 coordinates

Take one answer-predictor row, its canonical next token $y$ and one block. Let
$G$ be the MLP contribution of the block to the residual stream, and let $U$ be
the rows of the frozen head multiplied by the gain of the frozen final norm.

| Element | Garcia et al. | v4.6 block |
|---|---|---|
| Key | Token embedding on the unit sphere | $k$, the normalized MLP input when the block receives the teacher state $t_{L-1}$ and the training context $c_L^T$ |
| Candidate values | Output embeddings | Rows $U_v$ over the whole vocabulary |
| Margin | Smallest $\mathrm{MLP}(k)\cdot(v_y-v_j)$ over competitors $j$ | $m(k)=\min_{v\ne y}G(k)\cdot(U_y-U_v)$, the margin against the strongest alternative |
| Noisy key | Attention output near the key | $\tilde{k}$, the MLP input when the block receives $h_{L-1}$ and $c_L^S$ in the full student |
| Source of the noise | Junk tokens in the context | Transported error and context drift, separated by the [error-transport identity](hidden_loss.md#error-transport-through-the-deployed-student) |

### What the closed-form write would change

The construction sets the output matrix to the sum of $v_{f(i)}\phi(k_i)^{\top}$
over facts, with random gated features $\phi$. In a v4.6 block this touches four
rules, each an owner decision.

1. **Target.** The values are embeddings of answer tokens, a label target
   through the vocabulary. The contract admits teacher hidden states only. A
   compatible variant stores the teacher increment at the key. That is the
   ridge solution of a squared local loss restricted to `down_proj`.
2. **Update.** One joint solve over all keys replaces one gradient write per
   block and cohort. Its rank can reach the number of facts, above the adapter
   ranks used here, and base weights are frozen.
3. **Features.** A pretrained block has fixed SiLU features that already carry
   other content, which the write would have to preserve.
4. **Depth.** Vocabulary values have a direct meaning only near the output.
   Writing them in late blocks alone would break depth-uniform treatment.

### Measured: the compatible variant

`scripts/solve_block_memory.py` implements the variant of point 1. Its targets
are teacher hidden states, ordinary text is held in the same equation (point 3)
and every block gets the same kind of equation (point 4). The result is a LoRA
on `down_proj`, so base weights stay frozen (point 2). By default a block reads
what the solved blocks below it produce, which is v5's input rule and not
v4.6's; `--inputs teacher` keeps v4.6's inputs.

In December 2026 a separate program ran the same solver on GPT-1 (117M, 12
blocks, MLP width 3,072). The items were invented lines that GPT-1 recites with
the passage in its prompt. The scores are exact greedy recitation without it.

| Lines | Deployed tokens | Solved, rank 256 | Solved, full rank | End-to-end LoRA, rank 64 |
|---|---|---|---|---|
| 16 | 354 | 16 | 16 | 16 |
| 23 | 508 | 23 | 23 | not run |
| 48 | 1,064 | 34 | 38 | not run |
| 96 | 2,132 | 17 | 21 | not run |
| 156 | 3,467 | 1 | 3 | 153 |

- Lower ranks failed: for the 16 lines, rank 64 gave 3 and rank 128 gave 13.
- With v4.6's inputs, 48 lines gave 1 instead of 38 at full rank, because the
  small errors of independent blocks add up.
- Ordinary text still changed. At rank 256 the most likely next token stayed the
  same in 77% of places after 16 lines and in 69% after 48. End-to-end training
  that protects ordinary text kept 88% and recited all 16.
- The memory is tied to its prompt. With the question in other words it recited
  2 of 16; the model with the passage managed 11 and end-to-end training 16.
  After a different opening text it recited none.

Matching the state of every layer therefore ran out of room at one to two
thousand tokens here, even at full rank, long before the information count above
matters.

On SmolLM2-135M-Instruct the script itself wrote 16 short passages (1,100
tokens) at rank 256 with almost no protection of ordinary text; 13 were recited
exactly. Switched on only to recite, that memory let the untouched model answer
32 of 38 questions it had never been taught. See
[paper 3](../paper/paper3_recite_then_read.md). The script has not been run on a
pretrained Qwen.

### Testable consequence

On existing validation items, a stored association should keep
$m(\tilde{k})\gt0$ where $m(k)\gt0$. The definition, controls and reading of
this check are in the
[runtime-learning proposal](layerwise_runtime_learning_proposal_astra_max.md#later-note-recall-under-key-drift).
It has not been run on a model. `scripts/check_associative_margin_cpu.py`
rebuilds the closed-form MLP and the survival statistic on random vectors.

---

## Summary table

| Project | Training objective | Trains embedding/head? | Cross-block/layer gradient? | Student width vs teacher |
|---|---|---|---|---|
| DistillKit | end-to-end logit/feature KD | usually yes | yes (global) | usually smaller |
| DistillFlow | composable multi-strategy KD | usually yes | yes (global) | usually smaller |
| TRL online (GKD-style) | on/off-policy behavioral KL | yes | yes (global) | usually smaller |
| NeMo distillation | end-to-end/few-layer KD at scale | usually yes | yes (global) | usually smaller |
| TED / progressive blockwise KD | layer-matching + task loss | often yes | often yes (progressive) | usually smaller (compression) |
| ktransformers | n/a (inference-only) | n/a | n/a | n/a |
| Garcia et al. closed-form MLP | none; values written at stored keys, attention trained around the frozen MLP | no (frozen) | single block | n/a (constructed) |
| **selfupdate (v4.6, this branch)** | **block-local teacher-hidden matching only** | **never (frozen)** | **no (hard isolation per block/window)** | **same-width** |

## Action items

- [ ] Re-verify each project's current training recipe before citing in
      `paper/paper1`; these are orientation summaries, not audits.
- [ ] Cross-reference this table with the DistillLens contrasts in
      `docs/related_work_zo_and_distilllens.md` when drafting the related-work
      section.
- [ ] Decide whether to run the key-drift margin check of section 7 on a saved
      checkpoint.
- [ ] If ktransformers or a similar inference framework is ever adopted for
      Don Quijote-scale evaluation, document that integration separately —
      it does not change the training law described here.
