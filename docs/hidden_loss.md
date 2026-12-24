# Hidden losses in pipeline v4

For block `L`, let `x = stopgrad(context teacher h[L-1])`,
`s = student_block_L(x)`, and `t = teacher h[L]`.  The optimizer minimizes a
local distance `D(s, t)`.  Gradients flow through the student block that
produces `s`; they do not flow into `x`, `t`, another block, or the teacher.

This is the essential distinction:

- the local student block output `s` is differentiable and is what trains the
  student's weights;
- an end-to-end student trajectory is never a training input.  It is computed
  separately for ordinary full-forward token validation.

## Locality proof

With parameters partitioned by block, `s` depends only on `theta_L` because
`x` is detached and teacher-fixed. Therefore

```text
d D(s,t) / d theta_j = 0,  j != L.
```

The embedding, final norm, and vocabulary head are frozen.  Training-end
`certify_locality_v4` measures rather than assumes this: every foreign-block
and vocabulary-stack gradient must be exactly zero, while every owned block
must show local signal before checkpoint publication.

## Absolute local metrics

`HiddenLoss` supports geometric distances such as normalized MSE, MSE,
cosine, Huber, Charbonnier, clipped NMSE, contrastive/relational controls,
and frozen-artifact Mahalanobis/Jacobian variants.  Vocabulary-coordinate
metrics pass `s` and `t` through the frozen final norm/head (or a frozen
sample/sketch) as a measurement device.  `lens_kl`/`lens_js` likewise compare
local distributions while leaving the vocabulary stack unchanged.

`nmse` divides by the mean teacher size over all rows.  `row_nmse` divides each
row's error by that row's own teacher size:

```text
nmse     = mean_i |s_i - t_i|^2 / mean_i |t_i|^2
row_nmse = mean_i ( |s_i - t_i|^2 / |t_i|^2 )
```

Prefer `row_nmse` when the first token is among the rows
(`v4_loss_positions: visible`).  Pre-norm models give that token a giant state:
in SmolLM2-135M, block 12 makes its mean square 31,000 times a typical token's.
Under `nmse` every error is then measured in units of that one token, so the
shares of loss left cannot be compared from block to block, and block 12 follows
tiny errors in its giant output: its loss jumped to 29 times its start and had
11% left after 200 passes, against 4% under `row_nmse`.

Recall did not depend on the choice.  After 200 passes with Adam the model
recited 9 of 16 answers under `nmse` and 10 under `row_nmse`.  Adam rescales
every block's gradient; plain SGD does not, and its steps in blocks 12 to 28
would be 30 to 600 times smaller (derived, not run).

`vocab_cycle_mse` measures the complete frozen vocabulary round trip.  With
input embedding rows `W_in`, output-head rows `W_out`, and final norm `N`,

```text
C    = W_in^T W_out
z(h) = N(h) W_out^T W_in = N(h) C^T
loss = mean ||z(s)-z(t)||^2 / stopgrad(mean ||z(t)||^2)
```

The output-head bias, if present, cancels from the difference.  When weights
are tied, `C = W^T W`, but the induced cycle metric is `C^T C = C^2`; it is
therefore still distinct from `vocab_mse`, whose metric is only `W^T W`, and
from `embedding_mse`.  The squared singular spectrum can strongly amplify a
small set of vocabulary directions, so this arm requires initial gradient-
scale attribution before its raw learning rate is treated as comparable.

## Teacher-anchored local increment cosine

`delta_cosine` is the sole admitted increment objective.  For every
non-final block it uses the same detached teacher input already consumed by
the v4 block step:

```text
x_L       = stopgrad(teacher h[L-1])
delta_s,L = student_block_L(x_L) - x_L
delta_t,L = stopgrad(teacher h[L] - x_L)
loss_L    = 1 - cosine(delta_s,L, delta_t,L)
```

This is not the historical successive-student-state loss: neither increment
contains a student output from block `L-1`. Since both `x_L` and
`delta_t,L` are detached constants, `delta_s,L` depends only on `theta_L`, so

```text
d loss_L / d theta_j = 0,  j != L.
```

At the final block, cached `teacher h[n]` and `BlockStack.loss_view` are
post-final-norm, while `x_n` is the pre-norm block input (and for mHC models
may also precede the frozen stream-collapse head). Those tensors do not
describe an increment in one coordinate space. The final block therefore
uses the explicit fallback `1 - cosine(student_postnorm, teacher_postnorm)`;
it does not subtract `x_n`.

Every other historical `delta_*` / `multi_delta_*` objective and all
connected-window machinery remain rejected. A loss may not create credit
across blocks or apply depth-increasing weighting.

## Output metrics are evaluation only

Cross-entropy and KL at the token output are not hidden training losses.
Teacher-forced output evaluation measures final-block fidelity on teacher
inputs; the deployment-matched validation relay performs the ordinary
censored student full forward and predicts tokens. Both carry
`used_for_backward=false` and `optimizer_weight=0.0`.

See [training_pipeline_v4.md](training_pipeline_v4.md) for teacher-context
construction and [runtime.md](runtime.md) for the executable enforcement.

### A sufficient margin for greedy prefix recovery

Fix a natural passage-removed prompt and a canonical continuation $y_1,\ldots,y_T$. Compare teacher and full-student logits on the same prefix $y_{\lt t}$ with the deployment positions; the teacher's privileged information is part of the declared comparison. Write $\Delta z_t=z_t^S-z_t^T$ and $\gamma_t=z_t^T[y_t]-\max_{v\ne y_t}z_t^T[v]$. If

$$
\gamma_t>\max_v\Delta z_t[v]-\min_v\Delta z_t[v]
$$

for every $t\le k$, greedy generation from the student returns the first $k$ canonical tokens. Each pairwise margin can decrease by at most that logit range. The winning token therefore preserves the prefix used at the next step. A common logit shift cancels exactly. A failed sufficient inequality leaves the next token undecided. Distributional autoregressive KL requires information about the sampled prefixes. This is an evaluation result for the frozen readout. [Worked comparison](https://github.com/arivero/selfupdate/issues/4#issuecomment-7192996062)

The certified prefix is never longer than the greedy prefix. `decision_rows` in `src/selfupdate/eval/error_transport.py` returns both, and the first-wrong-token table counts correct tokens whose inequality fails.

## Error transport through the deployed student

A small block-local loss leaves the deployed student's error open, because the deployed block also reads a different attention context. This section separates the two effects exactly and carries them to the output logits. It is evaluation only: every quantity is detached, has zero optimizer weight and stays outside `HiddenLoss`.

The fundamental theorem of calculus, Hoeffding's lemma, the categorical covariance bound and the softmax-attention gain are standard. Their arrangement for frozen teacher K/V, with one control for each side of the split, belongs to this project ([issue #4](https://github.com/arivero/selfupdate/issues/4)). The text is unreviewed.

### Coordinates

Fix one item, its aligned token rows and evaluation mode. At block boundary $i=0,\ldots,L$ let $t_i$ be the teacher state (adapters off, passage visible), $h_i$ the full-student state (adapters on, passage censored) and $\delta_i=h_i-t_i$. Interior boundaries hold raw block outputs. The last boundary is post-final-norm, so block $L$ includes the frozen norm and every difference is taken inside one coordinate space.

Write $S_i(x;c)$ for student block $i$ applied to rows $x$ while everything else it reads is held in $c$: the K/V of every position, including the rows' own K/V, the mask, the positions and any per-layer token input. Two contexts occur.

- $c_i^T$ is the context of local training: adapters-off projections of $t_{i-1}$, with the passage keys masked.
- $c_i^S$ is the context realized in the full student pass: adapters-on projections of $h_{i-1}$ at the student's own positions.

A recurrent mixer has no K/V. Its context is its input outside the query rows, and the query rows pass through it jointly.

### The identity

Define the local residual and the context residual at the same teacher input,

$$
e_i=S_i(t_{i-1};c_i^T)-t_i,
$$

$$
d_i=S_i(t_{i-1};c_i^S)-S_i(t_{i-1};c_i^T).
$$

Then, for any block,

$$
\delta_i=S_i(h_{i-1};c_i^S)-S_i(t_{i-1};c_i^S)+d_i+e_i.
$$

The sum telescopes. It costs three evaluations of each block on the aligned rows and uses no derivative. The first difference is the error transported from earlier blocks. The local loss compares $S_i(t_{i-1};c_i^T)$ with $t_i$, so it responds to $e_i$ alone; $d_i$ never enters it.

When $S_i$ is absolutely continuous on the segment from $t_{i-1}$ to $h_{i-1}$, the transported term is $A_i\delta_{i-1}$ with the path-averaged Jacobian

$$
A_i=\int_0^1 D_xS_i(t_{i-1}+\tau\delta_{i-1};c_i^S) d\tau,
$$

and unrolling gives

$$
\delta_L=A_L\cdots A_1\delta_0+\sum_{i=1}^{L}A_L\cdots A_{i+1}(e_i+d_i),
$$

where the empty product is the identity. Signs are kept, so sources can cancel. For a linear functional $g$ of the final rows, set $g_L=g$ and $g_{i-1}=A_i^{\top}g_i$. One backward sweep then attributes $g\cdot\delta_L$ to every block:

$$
g\cdot\delta_L=g_0\cdot\delta_0+\sum_{i=1}^{L}g_i\cdot(e_i+d_i).
$$

The code evaluates $A_i^{\top}g_i$ by Gauss–Legendre quadrature. Since $g_i\cdot A_i\delta_{i-1}$ is also an endpoint difference, the quadrature error is measured at each block. Nodes are doubled until it is small, and the remainder is reported as its own term. The total is then exact, while the split between sources stays an estimate.

### What the two replays test

The observed $\delta_i$ and the computed sum differ by $h_i-S_i(h_{i-1};c_i^S)$, the student replay error. It is the complete reconstruction error of the identity, and it tests $c_i^S$.

An error in $c_i^T$ moves $e_i$ and $d_i$ by opposite amounts and leaves their sum unchanged. A closing sum therefore says nothing about the split. The teacher replay covers that side: the frozen block applied to $t_{i-1}$, with its recorded K/V and the passage visible, must return $t_i$. The report prints both errors.

### Norm budgets

If $\lVert A_i\rVert_2\le K_i$ on the whole segment, then

$$
\lVert\delta_L\rVert\le\Big(\prod_{i=1}^{L}K_i\Big)\lVert\delta_0\rVert+\sum_{i=1}^{L}\Big(\prod_{j=i+1}^{L}K_j\Big)(\lVert e_i\rVert+\lVert d_i\rVert).
$$

| Gain $K_i$ | Reading |
|---|---|
| Bound on the Jacobian norm over the segment | Certified bound, for the total and for each propagated source. |
| Measured secant gain, the norm of $A_i\delta_{i-1}$ over the norm of $\delta_{i-1}$ | Valid bound on the total for the measured rows only. The induction uses nothing else about $A_i$. |
| Jacobian norm at one point | Estimate. For $S(h)=h^2$ between $t=0$ and $h=2$ the Jacobian at $t$ is 0 and the error is 4. |

With held K/V a segment-wide constant for attention exists in closed form. The derivative of a softmax head with respect to its query is the attention-weighted covariance of values and keys divided by $\sqrt{d}$. Its norm is at most $\mathrm{diam}(v)\mathrm{diam}(k)/(4\sqrt{d})$ over the attended positions. The CPU check combines it with bounds for the RMS norm and the gated MLP on a toy model. There the certified budget exceeds the true error by one to two orders of magnitude, and the secant budget by a factor of about two. No segment-wide constant is computed for a real checkpoint.

### Frozen readout

With the frozen vocabulary matrix $W$, $\Delta z=W\delta_L$ exactly, because a head bias cancels. Let $R=\max_v\Delta z[v]-\min_v\Delta z[v]$, and let $P$ subtract the vocabulary mean. At temperature one

$$
\mathrm{KL}(p_T\Vert p_S)\le\frac{R^2}{8}\le\frac{1}{4}\lVert P\Delta z\rVert_2^2.
$$

For the first inequality, write the KL as the log of the mean of $e^{X}$ minus the mean of $X$, where $X=\Delta z[v]$ and $v$ is drawn from $p_T$; this is Hoeffding's lemma for a variable of range $R$. For the second, two centred entries that differ by $R$ contribute at least $R^2/2$ to the squared norm. The weaker form also follows directly from the Bregman form of the KL, because a categorical covariance has operator norm at most $1/2$. Two equally likely logits attain both constants in the limit of small changes. The squared norm adds up over the whole vocabulary while $R$ follows its extremes, so $R^2/8$ is the certificate to use.

The teacher's argmax survives whenever its gap $\gamma$ to the runner-up exceeds $R$. Since $R\le2\lVert P\Delta z\rVert_\infty$, the condition $2\lVert P\Delta z\rVert_\infty\lt\gamma$ suffices as well. Both bounds and both conditions are unchanged by a common shift of all student logits. A monotone final soft cap leaves the argmax statements unchanged; the KL then refers to the uncapped logits.

### Worked fixtures

`scripts/check_error_transport_cpu.py --only fixtures` reproduces these cases.

**Affine chain.** Take $S_i(x;c)=M_ix+b_i+c$ with $M_1=\mathrm{diag}(2,1)$ and $M_2$ the unit upper-triangular matrix with entry 1. The teacher states are $(0,0)$, $(1,0)$, $(1,1)$; $b_1=(3/2,0)$, $b_2=(0,3/4)$, $c^T=0$, $c_1^S=(0,1/4)$, $c_2^S=(-1,0)$ and $h_0=(1,0)$.

| Block | Transported | $d_i$ | $e_i$ | $\delta_i$ |
|---:|---|---|---|---|
| 1 | $(2,0)$ | $(0,1/4)$ | $(1/2,0)$ | $(5/2,1/4)$ |
| 2 | $(11/4,1/4)$ | $(-1,0)$ | $(0,-1/4)$ | $(7/4,0)$ |

Here $A_i=M_i$. Carried to the output, the input mismatch gives $(2,0)$, local fit $(1/2,-1/4)$ and context $(-3/4,1/4)$. They add up to $(7/4,0)$.

**Cancelling residuals.** Take $M_1=I$, $M_2=\mathrm{diag}(2,1)$, $e_1=(1,1)$, $e_2=(-2,-1)$ and no other source. The final error is zero, both local losses are positive and the norm budget is $2\sqrt{2}+\sqrt{5}\approx5.06$.

**Context shift.** Take $S(h;c)=h+c$ with teacher input and state zero, $c^T=0$ and $c^S=a$. The local loss is zero and the deployment error is $a$.

**Two logits.** Take teacher logits $(\gamma,0)$ and logit change $(-a/2,a/2)$, so $R=a$. The argmax survives exactly when $a\lt\gamma$, before and after adding any constant to both student logits.

The conventions for a real checkpoint, the command and the table are in [training_pipeline_v4.md](training_pipeline_v4.md#error-transport-diagnostic).
