"""Evaluation-only error transport through blocks with a held attention context.

``t_i`` and ``h_i`` are the teacher and full-student states at boundary ``i``
on the same aligned token rows.  ``S_i(x; c)`` is student block ``i`` applied
to rows ``x`` while everything else it reads (K/V, mask, positions, per-layer
token inputs) is held in ``c``.  ``c_T`` is the censored teacher context of
local training and ``c_S`` the context realized in the full student pass.  The
last boundary is post-final-norm, so ``S_L`` includes the frozen norm.  With
``delta_i = h_i - t_i``,

    delta_i = S_i(h_{i-1}; c_S) - S_i(t_{i-1}; c_S)     transported
            + S_i(t_{i-1}; c_S) - S_i(t_{i-1}; c_T)     context residual d_i
            + S_i(t_{i-1}; c_T) - t_i                   local residual   e_i

and the transported term equals ``A_i delta_{i-1}``, where ``A_i`` averages the
block Jacobian over the segment from ``t_{i-1}`` to ``h_{i-1}``.

The derivation, the coordinate conventions and the fixtures are in
docs/hidden_loss.md.  Every function takes detached tensors and returns
detached results; nothing here is reachable from ``HiddenLoss`` or an
optimizer.  A ``block`` argument is any callable ``block(rows, context)`` that
maps ``[Q, H]`` input rows to ``[Q, H]`` output rows.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache
from typing import Any, Callable, Sequence

import numpy as np
import torch

Block = Callable[[torch.Tensor, Any], torch.Tensor]

# How a reported number may be read; reports copy this map.
#   measured            endpoint evaluation, exact to rounding
#   certified_bound     inequality whose premises are all checked
#   a_posteriori_bound  valid for the measured rows only
#   estimate            depends on a quadrature split or a point Jacobian
NUMBER_STATUS = {
    "boundary_residuals": "measured",
    "reconstruction_error": "measured",
    "teacher_replay_error": "measured",
    "teacher_margin": "measured",
    "logit_changes": "measured",
    "kl": "measured",
    "correct_prefix": "measured",
    "kl_bound_l2": "certified_bound",
    "kl_bound_range": "certified_bound",
    "certified_prefix": "certified_bound",
    "norm_budget_with_secant_gains": "a_posteriori_bound",
    "lost_margin_by_block_and_source": "estimate",
}

EVALUATION_ONLY = {"evaluation_only": True, "used_for_backward": False,
                   "optimizer_weight": 0.0}


def worst(values) -> float:
    """Largest value; a NaN anywhere wins, so a broken check cannot pass."""
    return float(np.max(np.asarray(list(values), dtype=np.float64)))


def row_norms(rows: torch.Tensor) -> torch.Tensor:
    return torch.linalg.vector_norm(rows.double(), dim=-1)


def _require_detached(**tensors: torch.Tensor) -> None:
    attached = [name for name, value in tensors.items() if value.requires_grad]
    if attached:
        raise RuntimeError(
            f"error transport is evaluation-only; detach {attached}")


# ---------------------------------------------------------------------------
# The additive identity at one boundary
# ---------------------------------------------------------------------------

@dataclass
class BoundaryResiduals:
    """Signed float64 rows ``[Q, H]`` of one boundary.

    ``replay = h_i - S_i(h_{i-1}; c_S)`` vanishes in exact arithmetic.  It is
    the whole reconstruction error of the identity and it tests ``c_S``.  The
    split between ``local`` and ``context`` also depends on ``c_T``, which
    cancels in the sum; ``teacher_replay_error`` tests that side.
    """

    total: torch.Tensor
    transported: torch.Tensor
    context: torch.Tensor
    local: torch.Tensor
    replay: torch.Tensor
    scale: torch.Tensor          # max(|h_i|, |t_i|) per row

    def reconstruction_error(self) -> torch.Tensor:
        """Per-row ``|delta_i - (transported + d_i + e_i)|`` over the state norm."""
        gap = self.total - (self.transported + self.context + self.local)
        return row_norms(gap) / self.scale.clamp_min(1e-300)


@torch.no_grad()
def boundary_residuals(block: Block, *, teacher_input: torch.Tensor,
                       student_input: torch.Tensor,
                       teacher_output: torch.Tensor,
                       student_output: torch.Tensor,
                       teacher_context: Any,
                       student_context: Any) -> BoundaryResiduals:
    """Endpoint differences of one block; no derivative is involved."""
    _require_detached(teacher_input=teacher_input, student_input=student_input,
                      teacher_output=teacher_output,
                      student_output=student_output)
    replayed = block(student_input, student_context).double()
    shifted = block(teacher_input, student_context).double()
    fitted = block(teacher_input, teacher_context).double()
    student_output, teacher_output = student_output.double(), teacher_output.double()
    return BoundaryResiduals(
        total=student_output - teacher_output,
        transported=replayed - shifted,
        context=shifted - fitted,
        local=fitted - teacher_output,
        replay=student_output - replayed,
        scale=torch.maximum(row_norms(student_output), row_norms(teacher_output)))


@torch.no_grad()
def teacher_replay_error(teacher_block: Block, teacher_input: torch.Tensor,
                         teacher_output: torch.Tensor,
                         uncensored_context: Any) -> torch.Tensor:
    """Per-row relative error of the frozen block on its own recorded context.

    An error in the recorded teacher K/V, positions or targets moves ``e_i``
    and ``d_i`` by opposite amounts and leaves their sum unchanged.  Replaying
    the frozen block with the passage visible exposes it.
    """
    expected = teacher_output.double()
    replayed = teacher_block(teacher_input, uncensored_context).double()
    return row_norms(replayed - expected) / row_norms(expected).clamp_min(1e-300)


# ---------------------------------------------------------------------------
# The path-averaged Jacobian
# ---------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _segment_rule(nodes: int) -> tuple[tuple[float, float], ...]:
    points, weights = np.polynomial.legendre.leggauss(nodes)
    return tuple((float(p + 1) / 2, float(w) / 2) for p, w in zip(points, weights))


def averaged_vjp(block: Block, base: torch.Tensor, delta: torch.Tensor,
                 context: Any, covector: torch.Tensor,
                 nodes: int = 4) -> torch.Tensor:
    """Gauss-Legendre estimate of ``A_i^T g`` on the segment ``base + tau delta``."""
    total = torch.zeros_like(base, dtype=torch.float64)
    for tau, weight in _segment_rule(nodes):
        rows = (base.double() + tau * delta.double()).to(base.dtype)
        rows = rows.detach().requires_grad_(True)
        with torch.enable_grad():
            out = block(rows, context)
        grad, = torch.autograd.grad(out, rows, covector.to(out))
        total += weight * grad.double()
    return total


def averaged_jacobian(block: Block, base: torch.Tensor, delta: torch.Tensor,
                      context: Any, nodes: int = 16) -> torch.Tensor:
    """Explicit ``A_i`` as ``[Q, H, H]`` for a small block with independent rows."""
    basis = torch.eye(base.shape[-1], dtype=torch.float64, device=base.device)
    return torch.stack([
        averaged_vjp(block, base, delta, context, e.expand_as(base), nodes)
        for e in basis], dim=1)


def unroll_sources(jacobians: Sequence[torch.Tensor], initial: torch.Tensor,
                   residuals: Sequence[BoundaryResiduals]
                   ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Carry every signed source to the last boundary with explicit ``A_i``.

    Returns the propagated input mismatch ``[Q, H]`` and the propagated local
    and context residuals ``[L, Q, H]``.  Their sum is ``delta_L``.
    """
    initial, local, context = initial.double(), [], []
    for matrix, res in zip(jacobians, residuals):
        def carry(rows, matrix=matrix):
            return torch.einsum("qab,qb->qa", matrix, rows)
        initial = carry(initial)
        local = [carry(rows) for rows in local] + [res.local]
        context = [carry(rows) for rows in context] + [res.context]
    return initial, torch.stack(local), torch.stack(context)


@dataclass
class ChainLink:
    """One block of the realized chain, with what the backward sweep needs."""

    block: Block
    teacher_input: torch.Tensor
    student_input: torch.Tensor
    student_context: Any
    residuals: BoundaryResiduals


@dataclass
class FunctionalAttribution:
    """``g . delta_L`` split over its sources.

    ``input + sum(local) + sum(context) + replay + quadrature`` equals
    ``total`` to rounding.  ``quadrature`` is the measured error of the path
    integrals along the realized segments.  The split between sources is an
    estimate; ``converged`` says whether that measured error met ``rtol``.
    """

    total: float
    input: float
    local: list[float]
    context: list[float]
    replay: float
    quadrature: float
    nodes: list[int]
    converged: bool


def attribute_functional(links: Sequence[ChainLink], covector: torch.Tensor,
                         *, nodes: int = 4, max_nodes: int = 64,
                         rtol: float = 1e-3) -> FunctionalAttribution:
    """Pull ``g`` back through the realized segments.

    At each block ``g_i . transported_i = (A_i^T g_i) . delta_{i-1}``.  The left
    side is an endpoint difference, so the quadrature error is measured and the
    node count doubles until it is below ``rtol`` or ``max_nodes`` is reached.
    """
    covector = covector.double()

    def dot(left, right):
        return float((left * right).sum())

    total = dot(covector, links[-1].residuals.total)
    size = abs(total)
    local, context, used = [], [], []
    replay = quadrature = 0.0
    converged = True
    for link in reversed(links):
        res = link.residuals
        local.append(dot(covector, res.local))
        context.append(dot(covector, res.context))
        replay += dot(covector, res.replay)
        delta = link.student_input.double() - link.teacher_input.double()
        moved = dot(covector, res.transported)
        size = max(size, abs(moved))
        count = nodes
        while True:
            pulled = averaged_vjp(link.block, link.teacher_input, delta,
                                  link.student_context, covector, count)
            error = moved - dot(pulled, delta)
            if abs(error) <= rtol * size or count >= max_nodes:
                break
            count = min(2 * count, max_nodes)
        converged = converged and abs(error) <= rtol * size
        quadrature += error
        used.append(count)
        covector = pulled
    first = links[0]
    return FunctionalAttribution(
        total=total,
        input=dot(covector, first.student_input.double()
                  - first.teacher_input.double()),
        local=local[::-1], context=context[::-1], replay=replay,
        quadrature=quadrature, nodes=used[::-1], converged=converged)


# ---------------------------------------------------------------------------
# Norm budgets
# ---------------------------------------------------------------------------

def norm_budget(initial: torch.Tensor, residuals: Sequence[BoundaryResiduals],
                gains: Sequence[Any]) -> torch.Tensor:
    """``b_i = K_i b_{i-1} + |e_i| + |d_i| + |replay_i|`` per row.

    The result bounds ``|delta_L|`` when each ``K_i`` bounds the operator norm
    of the block Jacobian on the whole segment.  With point-Jacobian norms it
    is an estimate and can fall below the true error.
    """
    bound = row_norms(initial)
    for gain, res in zip(gains, residuals):
        bound = (gain * bound + row_norms(res.local) + row_norms(res.context)
                 + row_norms(res.replay))
    return bound


def secant_budget(initial: torch.Tensor,
                  residuals: Sequence[BoundaryResiduals]
                  ) -> tuple[torch.Tensor, torch.Tensor]:
    """The same recursion with the measured gain ``|A_i delta| / |delta|``.

    Only ``|A_i delta_{i-1}| <= K_i |delta_{i-1}|`` enters the induction, so
    the measured gain gives a valid bound for these rows without a Jacobian.
    It bounds the sum of the sources, not each propagated source, and says
    nothing about other rows.  Returns ``(bounds, gains)``, both ``[L, Q]``.
    """
    previous = bound = row_norms(initial)
    bounds, gains = [], []
    for res in residuals:
        moved = row_norms(res.transported)
        gain = moved / previous.clamp_min(1e-300)
        grown = torch.where(previous > 0, gain * bound, moved)
        gains.append(torch.where(previous > 0, gain, torch.zeros_like(gain)))
        bound = (grown + row_norms(res.local) + row_norms(res.context)
                 + row_norms(res.replay))
        bounds.append(bound)
        previous = row_norms(res.total)
    return torch.stack(bounds), torch.stack(gains)


# ---------------------------------------------------------------------------
# Frozen readout: per-decision certificates
# ---------------------------------------------------------------------------

def logit_range(change: torch.Tensor) -> torch.Tensor:
    return change.amax(-1) - change.amin(-1)


@dataclass
class DecisionRows:
    """Per-decision float64 readout quantities for canonical tokens ``target``.

    ``teacher_margin`` is ``z_T[y] - max_{v != y} z_T[v]``.  The changes are
    taken after removing the vocabulary mean of ``z_S - z_T``, so a common
    logit shift leaves every field unchanged.
    """

    target: torch.Tensor
    teacher_top: torch.Tensor
    student_top: torch.Tensor
    teacher_margin: torch.Tensor
    student_margin: torch.Tensor
    teacher_gap: torch.Tensor       # z_T top-1 minus top-2
    change_range: torch.Tensor      # max(dz) - min(dz)
    change_l2: torch.Tensor         # |P dz|_2
    change_inf: torch.Tensor        # |P dz|_inf
    target_change: torch.Tensor     # (P dz)[y]
    winner_change: torch.Tensor     # (P dz)[student_top]
    teacher_margin_over_winner: torch.Tensor   # z_T[y] - z_T[student_top]
    kl: torch.Tensor                # KL(p_T || p_S)
    rounding: torch.Tensor          # float64 allowance for the comparisons

    @property
    def kl_bound_l2(self) -> torch.Tensor:
        """``|P dz|_2^2 / 4``."""
        return self.change_l2.square() / 4

    @property
    def kl_bound_range(self) -> torch.Tensor:
        """``range(dz)^2 / 8`` (Hoeffding's lemma), never above the l2 form."""
        return self.change_range.square() / 8

    @property
    def certified(self) -> torch.Tensor:
        """Sufficient condition for the student to emit ``target``."""
        return self.teacher_margin > self.change_range + self.rounding

    @property
    def argmax_certified(self) -> torch.Tensor:
        """Sufficient condition for the student to keep the teacher argmax."""
        return self.teacher_gap > self.change_range + self.rounding

    @property
    def correct(self) -> torch.Tensor:
        return self.student_top == self.target

    @property
    def certified_prefix(self) -> int:
        return leading_true(self.certified)

    @property
    def correct_prefix(self) -> int:
        """Greedy prefix by induction: every earlier argmax was canonical."""
        return leading_true(self.correct)

    @classmethod
    def concatenate(cls, parts: Sequence["DecisionRows"]) -> "DecisionRows":
        return cls(**{field.name: torch.cat([getattr(part, field.name)
                                             for part in parts])
                      for field in fields(cls)})


def leading_true(mask: torch.Tensor) -> int:
    return int(mask.long().cumprod(0).sum())


@torch.no_grad()
def decision_rows(teacher_logits: torch.Tensor, student_logits: torch.Tensor,
                  target: torch.Tensor) -> DecisionRows:
    """Readout comparison at decisions that share the same canonical prefix."""
    if teacher_logits.shape != student_logits.shape or teacher_logits.dim() != 2:
        raise ValueError("teacher/student logits must be matching [T, V] arrays")
    if target.shape != teacher_logits.shape[:1]:
        raise ValueError("one canonical token per decision is required")
    _require_detached(teacher_logits=teacher_logits,
                      student_logits=student_logits)
    z_t, z_s = teacher_logits.double(), student_logits.double()
    index = target[:, None]

    def pick(logits, token):
        return logits.gather(1, token[:, None])[:, 0]

    def margin(logits):
        others = logits.scatter(1, index, -torch.inf)
        return pick(logits, target) - others.amax(-1)

    change = z_s - z_t
    centred = change - change.mean(-1, keepdim=True)
    top2 = z_t.topk(2, dim=-1)
    student_top = z_s.argmax(-1)
    log_t, log_s = z_t.log_softmax(-1), z_s.log_softmax(-1)
    largest = torch.maximum(z_t.abs().amax(-1), z_s.abs().amax(-1))
    return DecisionRows(
        target=target, teacher_top=top2.indices[:, 0], student_top=student_top,
        teacher_margin=margin(z_t), student_margin=margin(z_s),
        teacher_gap=top2.values[:, 0] - top2.values[:, 1],
        change_range=logit_range(change),
        change_l2=torch.linalg.vector_norm(centred, dim=-1),
        change_inf=centred.abs().amax(-1),
        target_change=pick(centred, target),
        winner_change=pick(centred, student_top),
        teacher_margin_over_winner=pick(z_t, target) - pick(z_t, student_top),
        kl=(log_t.exp() * (log_t - log_s)).sum(-1),
        rounding=16 * torch.finfo(torch.float64).eps * largest)
