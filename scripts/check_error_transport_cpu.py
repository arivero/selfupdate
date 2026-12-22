#!/usr/bin/env python
"""CPU self-check for the evaluation-only error-transport diagnostic.

A focused executable check with no stored fingerprint.  ``fixtures`` holds the
analytic cases of docs/hidden_loss.md, ``toy`` a random differentiable model
whose attention context is explicit, ``stack`` tiny random Transformers models
through the trainer's validation relay, ``trainer`` the training entry point
with and without the in-run diagnostic, and ``command`` the user command on a
saved tiny checkpoint.  Run one group with ``--only NAME``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections import namedtuple
from dataclasses import replace
from functools import partial
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F

from selfupdate.eval.error_transport import (
    ChainLink, attribute_functional, averaged_jacobian, averaged_vjp,
    boundary_residuals, decision_rows, norm_budget, row_norms, secant_budget,
    teacher_replay_error, unroll_sources, worst)
from selfupdate.eval.error_transport_relay import readout
from selfupdate.eval.first_wrong_token import (
    item_row, markdown_tables, summarize)

D = torch.float64


def close(left, right, tolerance=1e-12):
    left, right = torch.as_tensor(left, dtype=D), torch.as_tensor(right, dtype=D)
    gap = float((left - right).abs().max())
    assert gap <= tolerance, f"{gap} > {tolerance}"


# ---------------------------------------------------------------------------
# Analytic fixtures
# ---------------------------------------------------------------------------

def affine_block(matrix, shift):
    """``S(h; c) = M h + b + c`` on row vectors."""
    return lambda rows, context: rows @ matrix.T + shift + context


def chain(blocks, start_t, start_h, teacher_steps, contexts_t, contexts_s):
    """Links of a chain whose teacher is given by its own states."""
    links, t, h = [], start_t, start_h
    for block, t_next, c_t, c_s in zip(
            blocks, teacher_steps, contexts_t, contexts_s):
        h_next = block(h, c_s)
        links.append(ChainLink(block, t, h, c_s, boundary_residuals(
            block, teacher_input=t, student_input=h, teacher_output=t_next,
            student_output=h_next, teacher_context=c_t, student_context=c_s)))
        t, h = t_next, h_next
    return links


def residuals_of(links):
    return [link.residuals for link in links]


def jacobians_of(links, nodes):
    return [averaged_jacobian(
        link.block, link.teacher_input,
        link.student_input - link.teacher_input, link.student_context, nodes)
        for link in links]


def check_affine_chain():
    """Two affine blocks with input mismatch, local and context residuals."""
    m1 = torch.tensor([[2., 0.], [0., 1.]], dtype=D)
    m2 = torch.tensor([[1., 1.], [0., 1.]], dtype=D)
    zero = torch.zeros(1, 2, dtype=D)
    teacher = [zero, torch.tensor([[1., 0.]], dtype=D),
               torch.tensor([[1., 1.]], dtype=D)]
    blocks = [affine_block(m1, torch.tensor([1.5, 0.], dtype=D)),
              affine_block(m2, torch.tensor([0., 0.75], dtype=D))]
    c_t = [zero, zero]
    c_s = [torch.tensor([[0., 0.25]], dtype=D), torch.tensor([[-1., 0.]], dtype=D)]
    links = chain(blocks, zero, torch.tensor([[1., 0.]], dtype=D),
                  teacher[1:], c_t, c_s)
    first, second = residuals_of(links)
    close(first.local, [[0.5, 0.]])
    close(first.context, [[0., 0.25]])
    close(first.transported, [[2., 0.]])
    close(first.total, [[2.5, 0.25]])
    close(second.local, [[0., -0.25]])
    close(second.context, [[-1., 0.]])
    close(second.transported, [[2.75, 0.25]])
    close(second.total, [[1.75, 0.]])
    jacobians = jacobians_of(links, nodes=1)
    close(jacobians[0][0], m1)
    close(jacobians[1][0], m2)
    start, local, context = unroll_sources(
        jacobians, links[0].student_input - links[0].teacher_input,
        residuals_of(links))
    close(start, [[2., 0.]])
    close(local.sum(0), [[0.5, -0.25]])
    close(context.sum(0), [[-0.75, 0.25]])
    close(start + local.sum(0) + context.sum(0), second.total)
    gains = [torch.linalg.matrix_norm(m, 2) for m in (m1, m2)]
    initial = links[0].student_input - links[0].teacher_input
    assert float(norm_budget(initial, residuals_of(links), gains)) >= 1.75
    print("PASS fixtures: affine two-block chain, identity and unrolled sum")


def check_cancelling_residuals():
    """Opposite local residuals: zero final error, positive norm budget."""
    m2 = torch.tensor([[2., 0.], [0., 1.]], dtype=D)
    eye, zero = torch.eye(2, dtype=D), torch.zeros(1, 2, dtype=D)
    e1 = torch.tensor([1., 1.], dtype=D)
    blocks = [affine_block(eye, e1), affine_block(m2, -(m2 @ e1))]
    links = chain(blocks, zero, zero, [zero, zero], [zero] * 2, [zero] * 2)
    first, second = residuals_of(links)
    close(first.local, [[1., 1.]])
    close(second.local, [[-2., -1.]])
    close(second.total, zero)
    gains = [torch.tensor(1., dtype=D), torch.tensor(2., dtype=D)]
    close(norm_budget(zero, residuals_of(links), gains),
          2 * math.sqrt(2) + math.sqrt(5))
    probe = torch.tensor([[1., 0.]], dtype=D)
    split = attribute_functional(links, probe, nodes=1)
    close(split.local, [2., -2.])
    close([split.total, split.quadrature, split.input], [0., 0., 0.])
    print("PASS fixtures: cancelling residuals, signed sum 0, norm budget 5.06")


def check_context_shift():
    """``S(h; c) = h + c``: zero local loss, deployment error equal to c_S."""
    zero, shift = torch.zeros(1, 2, dtype=D), torch.tensor([[3., -4.]], dtype=D)
    block = affine_block(torch.eye(2, dtype=D), torch.zeros(2, dtype=D))
    res = residuals_of(chain([block], zero, zero, [zero], [zero], [shift]))[0]
    close(res.local, zero)
    close(res.context, shift)
    close(res.total, shift)
    print("PASS fixtures: zero local loss with context shift")


def check_point_jacobian_is_no_bound():
    """``S(h) = h^2`` from 0: the Jacobian at the teacher misses the segment."""
    def block(rows, _context):
        return rows.square()
    zero, two = torch.zeros(1, 1, dtype=D), torch.full((1, 1), 2., dtype=D)
    links = chain([block], zero, two, [zero], [None], [None])
    at_teacher = averaged_vjp(block, zero, zero, None, torch.ones_like(zero), 1)
    along = averaged_vjp(block, zero, two, None, torch.ones_like(zero), 1)
    close(at_teacher, 0.)
    close(along, 2.)
    actual = row_norms(links[0].residuals.total)
    estimate = norm_budget(two, residuals_of(links), [at_teacher.abs().max()])
    segment = norm_budget(two, residuals_of(links), [4.])
    assert float(estimate) < float(actual) <= float(segment)
    print("PASS fixtures: point-Jacobian estimate 0 below the true error 4")


def check_two_logit_readout():
    """Argmax threshold, common shift and sharpness of the KL constants."""
    gamma, target = 1.0, torch.tensor([0])
    teacher = torch.tensor([[gamma, 0.]], dtype=D)
    for loss, keeps in ((0.999, True), (1.001, False)):
        change = torch.tensor([[-loss / 2, loss / 2]], dtype=D)
        rows = decision_rows(teacher, teacher + change, target)
        assert bool(rows.certified) is keeps and bool(rows.correct) is keeps
        close(rows.change_range, loss)
        close(2 * rows.change_inf, rows.change_range)
        close(rows.kl_bound_l2, rows.kl_bound_range)
        assert float(rows.kl) <= float(rows.kl_bound_range)
        shifted = decision_rows(teacher, teacher + change + 7.25, target)
        for name in ("teacher_margin", "student_margin", "change_range",
                     "change_l2", "change_inf", "target_change",
                     "winner_change", "kl"):
            close(getattr(rows, name), getattr(shifted, name), 1e-12)
        assert bool(shifted.certified) is keeps
    even, small = torch.zeros(1, 2, dtype=D), 1e-3
    rows = decision_rows(
        even, torch.tensor([[small, -small]], dtype=D), target)
    close(rows.kl / rows.kl_bound_l2, 1., 1e-6)
    print("PASS fixtures: two-logit threshold, common shift, sharp KL constant")


def check_random_readouts():
    """KL bounds and the sufficient margin on random and near-critical logits."""
    rng = torch.Generator().manual_seed(3)
    seen = 0
    for scale in (0.01, 0.1, 1., 10.):
        teacher = torch.randn(20000, 12, generator=rng) * 3
        student = teacher + scale * torch.randn(20000, 12, generator=rng) + 5
        rows = decision_rows(teacher, student, teacher.argmax(-1))
        assert not bool((rows.certified & ~rows.correct).any())
        assert not bool((rows.argmax_certified
                         & (rows.teacher_top != rows.student_top)).any())
        assert bool((rows.kl <= rows.kl_bound_range + 1e-12).all())
        assert bool((rows.kl_bound_range <= rows.kl_bound_l2 + 1e-12).all())
        assert bool((rows.change_range <= 2 * rows.change_inf + 1e-12).all())
        seen += int(rows.certified.sum())
    assert 0 < seen < 80000
    # Worst case of the inequality: the target loses and its runner-up gains.
    teacher = torch.randn(20000, 12, generator=rng, dtype=D)
    target = teacher.argmax(-1)
    top = teacher.topk(2, dim=-1)
    gap = top.values[:, 0] - top.values[:, 1]
    factor = 1 + 1e-15 * torch.randint(-4, 5, gap.shape, generator=rng)
    change = torch.zeros_like(teacher)
    change.scatter_(1, target[:, None], -(gap * factor / 2)[:, None])
    change.scatter_(1, top.indices[:, 1:], (gap * factor / 2)[:, None])
    rows = decision_rows(teacher, teacher + change, target)
    assert not bool((rows.certified & ~rows.correct).any())
    print("PASS fixtures: 100000 random decisions, no certified error")


def check_nan_is_never_hidden():
    """A NaN after a finite value must reach every aggregated check."""
    nan = float("nan")
    for values in ((0., nan), (nan, 0.), (1e-7, nan, 2e-7)):
        assert math.isnan(worst(values))
    head = torch.nn.Linear(2, 3, bias=False, dtype=D)
    rows = torch.tensor([[1., 0.], [nan, 0.]], dtype=D)
    trace = SimpleNamespace(
        decision_index=torch.arange(2), target=torch.zeros(2, dtype=torch.long),
        teacher_final=rows, student_final=rows)
    _, error = readout(SimpleNamespace(lm_head=head), trace, chunk_rows=1)
    assert math.isnan(error)
    print("PASS fixtures: a non-finite value fails the aggregated checks")


def check_validation():
    """``v4_error_transport_items``: off by default, refused where undefined."""
    from selfupdate.config import ExperimentConfig
    from selfupdate.train.validate import validate_knob_schedule

    def config(items, **changes):
        cfg = ExperimentConfig()
        cfg.train.lora.enabled = True
        cfg.train.v4_error_transport_items = items
        for name, value in changes.items():
            target = cfg.train.lora if name == "enabled" else cfg.train
            setattr(target, name, value)
        return cfg

    default = ExperimentConfig()
    assert default.train.v4_error_transport_items == 0
    validate_knob_schedule(default)
    validate_knob_schedule(config(4))
    refused = (
        {"v4_stage": 0, "v4_stage_splits": [2], "micro_batch": 2},
        {"enabled": False},
        {"v4_relay_every_cohorts": 0},
        {"v4_weight_residency": "rotate"},
        {"v4_context_source": "flow_censored_teacher"},
        {"moe_mode": "teacher_forced"},
        {"v4_error_transport_items": -1},
    )
    for changes in refused:
        try:
            validate_knob_schedule(config(4, **changes))
        except ValueError as error:
            assert "v4_error_transport_items" in str(error), (changes, error)
        else:
            raise AssertionError(f"accepted {changes}")
    print("PASS fixtures: error-transport knob accepted by default, refused "
          f"in {len(refused)} unsupported configurations")


# ---------------------------------------------------------------------------
# Toy model with an explicit attention context
# ---------------------------------------------------------------------------

EPS = 1e-2
Held = namedtuple("Held", "keys values bias")


def rms_norm(x):
    return x / (x.square().mean(-1, keepdim=True) + EPS).sqrt()


def split_heads(x, heads):
    return x.view(len(x), heads, -1).transpose(0, 1)


class Toy:
    """Tiny pre-norm transformer in float64 with frozen embedding and head."""

    def __init__(self, seed, *, width=12, heads=2, hidden=20, depth=3,
                 vocab=17, scale=0.5):
        rng = torch.Generator().manual_seed(seed)

        def draw(*shape, size=1.):
            return size * torch.randn(*shape, generator=rng, dtype=D)

        self.heads, self.depth, self.vocab = heads, depth, vocab
        self.embed, self.head = draw(vocab, width), draw(vocab, width)
        self.blocks = [{
            **{name: draw(width, width, size=scale / math.sqrt(width))
               for name in ("q", "k", "v", "o")},
            "gate": draw(width, hidden, size=scale / math.sqrt(width)),
            "up": draw(width, hidden, size=scale / math.sqrt(width)),
            "down": draw(hidden, width, size=scale / math.sqrt(hidden)),
        } for _ in range(depth)]

    def adapted(self, seed, size, rank=2):
        """Low-rank change of every block matrix; embedding and head shared."""
        rng = torch.Generator().manual_seed(seed)
        other = object.__new__(Toy)
        other.__dict__.update(self.__dict__)
        other.blocks = [{name: matrix + size * (
            torch.randn(len(matrix), rank, generator=rng, dtype=D)
            @ torch.randn(rank, matrix.shape[1], generator=rng, dtype=D)
            / math.sqrt(rank * matrix.shape[1]))
            for name, matrix in block.items()} for block in self.blocks]
        return other

    def bias(self, query, keys, keep):
        """Causal, censored additive bias with a linear distance penalty."""
        distance = query[:, None] - keys[None, :]
        allowed = (distance >= 0) & keep[None, :]
        return torch.where(allowed, -0.05 * distance.double(), -torch.inf)

    def held(self, layer, states, positions, keep, rows):
        """Context of ``rows`` recorded from a full block input."""
        block, normed = self.blocks[layer], rms_norm(states)
        return Held(split_heads(normed @ block["k"], self.heads),
                    split_heads(normed @ block["v"], self.heads),
                    self.bias(positions[rows], positions, keep))

    def run(self, layer, rows, context):
        """``S_layer(rows; context)`` with an explicit softmax."""
        block = self.blocks[layer]
        query = split_heads(rms_norm(rows) @ block["q"], self.heads)
        scores = query @ context.keys.transpose(1, 2) / math.sqrt(query.shape[-1])
        mixed = (scores + context.bias).softmax(-1) @ context.values
        mid = rows + mixed.transpose(0, 1).reshape(len(rows), -1) @ block["o"]
        normed = rms_norm(mid)
        out = mid + (F.silu(normed @ block["gate"]) * (normed @ block["up"])
                     ) @ block["down"]
        return rms_norm(out) if layer == self.depth - 1 else out

    def forward(self, ids, positions, keep):
        """Ordinary full pass through fused attention; every boundary state."""
        states = [self.embed[ids]]
        for layer, block in enumerate(self.blocks):
            x, normed = states[-1], rms_norm(states[-1])
            query, key, value = (split_heads(normed @ block[n], self.heads)[None]
                                 for n in ("q", "k", "v"))
            mixed = F.scaled_dot_product_attention(
                query, key, value,
                attn_mask=self.bias(positions, positions, keep))[0]
            mid = x + mixed.transpose(0, 1).reshape(len(x), -1) @ block["o"]
            normed = rms_norm(mid)
            out = mid + (F.silu(normed @ block["gate"])
                         * (normed @ block["up"])) @ block["down"]
            states.append(rms_norm(out) if layer == self.depth - 1 else out)
        return states

    def logits(self, rows):
        return 2. * rows @ self.head.T

    def greedy(self, prompt, steps):
        ids = list(prompt)
        for _ in range(steps):
            sequence = torch.tensor(ids)
            states = self.forward(sequence, torch.arange(len(ids)),
                                  torch.ones(len(ids), dtype=torch.bool))
            ids.append(int(self.logits(states[-1][-1:]).argmax()))
        return ids[len(prompt):]


ToyItem = namedtuple("ToyItem", "prefix passage question target")


def toy_item(seed, *, passage=6, question=4):
    rng = torch.Generator().manual_seed(seed)

    def draw(count):
        return torch.randint(0, 17, (count,), generator=rng).tolist()

    return ToyItem(draw(3), draw(passage), draw(question), ())


def toy_trace(teacher, student, item, *, removed=True, teacher_slip=0,
              student_slip=0):
    """The full pipeline of one item: ordinary passes, contexts, residuals."""
    count = len(item.target)
    t_ids = torch.tensor([*item.prefix, *item.passage, *item.question,
                          *item.target])
    t_pos = torch.arange(len(t_ids))
    keep = torch.ones(len(t_ids), dtype=torch.bool)
    censored = keep.clone()
    censored[len(item.prefix):len(item.prefix) + len(item.passage)] = False
    s_ids, s_keep = (t_ids[censored], keep[censored]) if removed else (t_ids, censored)
    s_pos = torch.arange(len(s_ids))
    t_rows = torch.arange(len(t_ids) - count - 1, len(t_ids) - 1)
    s_rows = t_rows - (len(t_ids) - len(s_ids))
    t_states = teacher.forward(t_ids, t_pos, keep)
    s_states = student.forward(s_ids, s_pos, s_keep)
    links, replay = [], []
    for layer in range(teacher.depth):
        block = partial(student.run, layer)
        c_t = teacher.held(layer, t_states[layer], t_pos, censored,
                           t_rows - teacher_slip)
        c_s = student.held(layer, s_states[layer], s_pos, s_keep,
                           s_rows - student_slip)
        visible = teacher.held(layer, t_states[layer], t_pos, keep,
                               t_rows - teacher_slip)
        t_in, t_out = t_states[layer][t_rows], t_states[layer + 1][t_rows]
        h_in, h_out = s_states[layer][s_rows], s_states[layer + 1][s_rows]
        replay.append(teacher_replay_error(
            partial(teacher.run, layer), t_in, t_out, visible))
        links.append(ChainLink(block, t_in, h_in, c_s, boundary_residuals(
            block, teacher_input=t_in, student_input=h_in,
            teacher_output=t_out, student_output=h_out,
            teacher_context=c_t, student_context=c_s)))
    decisions = decision_rows(
        teacher.logits(t_states[-1][t_rows]), student.logits(s_states[-1][s_rows]),
        torch.tensor(item.target))
    prompt = [*item.prefix, *item.question]
    return SimpleNamespace(links=links, replay=torch.stack(replay),
                           decisions=decisions, prompt=prompt)


def worst_reconstruction(links):
    return max(float(res.reconstruction_error().max())
               for res in residuals_of(links))


def with_target(teacher, item, count):
    """Canonical continuation: what the passage-bearing teacher emits."""
    prompt = [*item.prefix, *item.passage, *item.question]
    return item._replace(target=tuple(teacher.greedy(prompt, count)))


def check_toy_identity():
    for seed in range(6):
        teacher = Toy(seed)
        student = teacher.adapted(seed + 50, 0.2)
        item = with_target(teacher, toy_item(seed), 7)
        for removed in (True, False):
            trace = toy_trace(teacher, student, item, removed=removed)
            assert worst_reconstruction(trace.links) < 1e-13
            assert float(trace.replay.max()) < 1e-13
            assert all(float(row_norms(part).min()) > 1e-4
                       for res in residuals_of(trace.links)
                       for part in (res.local, res.context, res.total))
    print("PASS toy: identity closes to rounding in both student views")


def check_toy_separation():
    """Each source is switched off alone and its term vanishes alone."""
    teacher = Toy(1)
    student = teacher.adapted(2, 0.2)
    item = with_target(teacher, toy_item(1), 6)
    # Same weights, no passage, same prompt: nothing to report.
    bare = item._replace(passage=[])
    quiet = toy_trace(teacher, teacher, bare)
    assert max(float(row_norms(res.total).max())
               for res in residuals_of(quiet.links)) < 1e-13
    # Changed weights, identical context: all of the error is local fit.
    links = toy_trace(teacher, student, item).links
    t_in, c_s = links[1].teacher_input, links[1].student_context
    t_out = links[2].teacher_input
    res = boundary_residuals(
        links[1].block, teacher_input=t_in, student_input=links[1].student_input,
        teacher_output=t_out, student_output=links[2].student_input,
        teacher_context=c_s, student_context=c_s)
    assert float(res.context.abs().max()) == 0.
    assert float(row_norms(res.local).min()) > 1e-3
    assert float(res.reconstruction_error().max()) < 1e-13
    # Same weights, one other question token: all of the error is context.
    other = bare._replace(question=[(bare.question[0] + 1) % 17,
                                    *bare.question[1:]])
    t_ids = torch.tensor([*bare.prefix, *bare.question, *bare.target])
    s_ids = torch.tensor([*other.prefix, *other.question, *other.target])
    positions = torch.arange(len(t_ids))
    keep = torch.ones(len(t_ids), dtype=torch.bool)
    rows = torch.arange(len(t_ids) - len(bare.target) - 1, len(t_ids) - 1)
    t_states = teacher.forward(t_ids, positions, keep)
    s_states = teacher.forward(s_ids, positions, keep)
    for layer in range(teacher.depth):
        res = boundary_residuals(
            partial(teacher.run, layer),
            teacher_input=t_states[layer][rows],
            student_input=s_states[layer][rows],
            teacher_output=t_states[layer + 1][rows],
            student_output=s_states[layer + 1][rows],
            teacher_context=teacher.held(layer, t_states[layer], positions, keep, rows),
            student_context=teacher.held(layer, s_states[layer], positions, keep, rows))
        assert float(row_norms(res.local).max()) < 1e-13
        assert float(row_norms(res.context).min()) > 1e-4
        assert float(res.reconstruction_error().max()) < 1e-13
    print("PASS toy: local fit and context drift vanish separately")


def check_toy_capture_errors():
    """What each control detects when a recorded context is one row off."""
    teacher = Toy(4)
    student = teacher.adapted(5, 0.2)
    item = with_target(teacher, toy_item(4), 6)
    good = toy_trace(teacher, student, item)
    bad_teacher = toy_trace(teacher, student, item, teacher_slip=1)
    assert worst_reconstruction(bad_teacher.links) < 1e-13
    assert float(bad_teacher.replay.max()) > 1e-3
    moved = max(float((a.local - b.local).abs().max()) for a, b in zip(
        residuals_of(good.links), residuals_of(bad_teacher.links)))
    assert moved > 1e-3
    bad_student = toy_trace(teacher, student, item, student_slip=1)
    assert worst_reconstruction(bad_student.links) > 1e-3
    print("PASS toy: the sum exposes a wrong student context, "
          "the teacher replay a wrong teacher context")


def check_toy_path_integral():
    teacher = Toy(7)
    student = teacher.adapted(8, 0.3)
    item = with_target(teacher, toy_item(7), 4)
    links = toy_trace(teacher, student, item).links
    residuals = residuals_of(links)
    initial = links[0].student_input - links[0].teacher_input
    errors = []
    for nodes in (1, 2, 4, 8, 16):
        jacobians = jacobians_of(links, nodes)
        start, local, context = unroll_sources(jacobians, initial, residuals)
        errors.append(float((start + local.sum(0) + context.sum(0)
                             - residuals[-1].total).abs().max()))
    assert errors[-1] < 1e-12 and errors[0] > 1e-6
    assert all(later < earlier or later < 1e-13
               for earlier, later in zip(errors, errors[1:]))
    probe = torch.randn(initial.shape, generator=torch.Generator().manual_seed(1),
                        dtype=D)
    split = attribute_functional(links, probe, nodes=2, rtol=1e-9)
    assert split.converged and max(split.nodes) > 2
    close(split.input + sum(split.local) + sum(split.context) + split.replay
          + split.quadrature, split.total, 1e-12)
    close(split.local, (probe * local).sum((1, 2)), 1e-8)
    close(split.context, (probe * context).sum((1, 2)), 1e-8)
    coarse = attribute_functional(links, probe, nodes=1, max_nodes=1, rtol=1e-9)
    assert not coarse.converged
    print("PASS toy: unrolled identity with path-averaged Jacobians, error "
          + " -> ".join(f"{e:.0e}" for e in errors))


def spectral(matrix):
    return float(torch.linalg.matrix_norm(matrix, 2))


def certified_gain(model, layer, base, delta, context):
    """Closed-form bound on the block Jacobian over one whole segment.

    RMS norm: ``|DN| <= 1 / rho`` with ``rho`` minimal on the path.  Attention
    with held K/V: the query Jacobian is ``Cov_p(v, k) / sqrt(d)`` and every
    covariance is at most ``diam(v) diam(k) / 4``.  Gated MLP: its input has
    norm at most ``sqrt(H)`` and ``|silu'| < 1.1``.
    """
    block, width = model.blocks[layer], len(base)

    def rho(length):
        return math.sqrt(max(length, 0.) ** 2 / width + EPS)

    step = float(delta @ delta)
    tau = min(1., max(0., -float(base @ delta) / step)) if step else 0.
    inner = 0.
    allowed = torch.isfinite(context.bias)
    for keys, values in zip(context.keys, context.values):
        diameters = [float(torch.cdist(part[allowed], part[allowed]).max())
                     for part in (keys, values)]
        inner = max(inner, diameters[0] * diameters[1])
    inner /= 4 * math.sqrt(context.keys.shape[-1])
    attention = 1 + (spectral(block["q"]) * inner * spectral(block["o"])
                     / rho(float((base + tau * delta).norm())))
    row = Held(context.keys, context.values, context.bias[None])
    query = split_heads(rms_norm(base[None]) @ block["q"], model.heads)
    scores = query @ row.keys.transpose(1, 2) / math.sqrt(query.shape[-1])
    mid = base + ((scores + row.bias).softmax(-1) @ row.values
                  ).transpose(0, 1).reshape(-1) @ block["o"]
    reach = attention * math.sqrt(step)
    size = math.sqrt(width)
    gate, up = (float(block[n].norm(dim=0).max()) for n in ("gate", "up"))
    mlp = spectral(block["down"]) * (
        1.1 * up * size * spectral(block["gate"])
        + gate * size * spectral(block["up"])) / rho(float(mid.norm()) - reach)
    final_norm = 1 / rho(0.) if layer == model.depth - 1 else 1.
    return attention * (1 + mlp) * final_norm


def check_toy_bounds():
    ratios = []
    for seed in range(4):
        teacher = Toy(seed, scale=0.3)
        student = teacher.adapted(seed + 9, 0.02)
        item = with_target(teacher, toy_item(seed), 5)
        links = toy_trace(teacher, student, item).links
        residuals = residuals_of(links)
        initial = links[0].student_input - links[0].teacher_input
        actual = row_norms(residuals[-1].total)
        running, secants = secant_budget(initial, residuals)
        for bound, res in zip(running, residuals):
            assert bool((row_norms(res.total) <= bound + 1e-13).all())
        measured = running[-1]
        gains = torch.tensor([[certified_gain(
            student, i, link.teacher_input[q],
            link.student_input[q] - link.teacher_input[q],
            Held(link.student_context.keys, link.student_context.values,
                 link.student_context.bias[q]))
            for q in range(len(actual))] for i, link in enumerate(links)], dtype=D)
        jacobians = jacobians_of(links, 8)
        for i, matrix in enumerate(jacobians):
            assert bool((torch.linalg.matrix_norm(matrix, 2) <= gains[i]).all())
        assert bool((secants <= gains).all())
        certified = norm_budget(initial, residuals, list(gains))
        assert bool((measured <= certified).all())
        _, local, context = unroll_sources(jacobians, initial, residuals)
        for i in range(len(links)):
            tail = gains[i + 1:].prod(0)
            for carried, source in ((local[i], residuals[i].local),
                                    (context[i], residuals[i].context)):
                assert bool((row_norms(carried)
                             <= tail * row_norms(source) + 1e-13).all())
        ratios.append((float((measured / actual).median()),
                       float((certified / actual).median())))
    print("PASS toy: certified segment gains; median budget over true error "
          + ", ".join(f"{a:.1f} (secant) {b:.0e} (certified)"
                      for a, b in ratios))


def toy_panel():
    """Two task types, several adapter sizes, some non-teacher targets."""
    panel = []
    for seed in range(24):
        kind = "cloze" if seed % 2 else "next"
        teacher = Toy(100 + seed)
        size = (0.003, 0.03, 0.1, 0.3)[seed // 2 % 4]
        student = teacher.adapted(200 + seed, size)
        item = toy_item(seed, passage=(0, 2, 6)[seed % 3])
        item = with_target(teacher, item, 3 if kind == "cloze" else 9)
        if seed % 6 == 5:
            wrong = list(item.target)
            wrong[1] = (wrong[1] + 1) % 17
            item = item._replace(target=tuple(wrong))
        panel.append((f"{kind}-{seed:02d}", kind, teacher, student, item))
    return panel


def check_toy_prefix_and_table():
    results, inside, uncertified = [], 0, 0
    for name, kind, teacher, student, item in toy_panel():
        trace = toy_trace(teacher, student, item)
        decisions = trace.decisions
        emitted = student.greedy(trace.prompt, len(item.target))
        true_prefix = 0
        while (true_prefix < len(emitted)
               and emitted[true_prefix] == item.target[true_prefix]):
            true_prefix += 1
        assert decisions.certified_prefix <= true_prefix == decisions.correct_prefix
        inside += 0 < decisions.certified_prefix < true_prefix
        uncertified += int((~decisions.certified[:true_prefix]).sum())
        split = None
        if true_prefix < len(item.target):
            direction = (student.head[decisions.student_top[true_prefix]]
                         - student.head[item.target[true_prefix]]) * 2.
            covector = torch.zeros_like(trace.links[-1].student_input)
            covector[true_prefix] = direction
            split = attribute_functional(trace.links, covector, rtol=1e-6)
            close(split.total, decisions.winner_change[true_prefix]
                  - decisions.target_change[true_prefix], 1e-11)
        results.append((name, kind, decisions, emitted[:true_prefix + 1], split))
    assert inside and uncertified, "the panel must separate the two lengths"
    # Declare one observed wrong token to be the stop token.
    stop = next(emitted[-1] for _, _, _, emitted, split in results if split)
    rows = []
    for name, kind, decisions, emitted, split in results:
        rows.append(item_row(name, kind, decisions=decisions, stop_id=stop,
                             emitted=emitted, hidden=True, attribution=split))
        first = rows[-1]["first_wrong"]
        assert (first is None) == (split is None)
        if first:
            assert first["index"] == len(emitted) - 1
            assert first["student_token"] == emitted[-1]
            assert first["early_stop"] == (emitted[-1] == stop)
            assert (first["teacher_margin"] > 0) == (
                rows[-1]["outcome"] == "margin_lost")
            parts = first["attribution"]
            close(parts["input"] + parts["local_fit"] + parts["context"]
                  + parts["remainder"], first["lost_margin"], 1e-5)
            close(first["student_token_logit_change"]
                  - first["canonical_logit_change"], first["lost_margin"], 1e-5)
    rows.append(item_row("cloze-absent", "cloze",
                         missing=["checkpoint: no PEFT adapter"]))
    groups = summarize(json.loads(json.dumps(rows)))
    assert set(groups) == {"cloze", "next"}
    for kind, group in groups.items():
        mine = [row for row in rows if row["kind"] == kind]
        assert group["items"] == len(mine)
        assert group["evaluated"] == sum("outcome" in row for row in mine)
        assert sum(group["outcomes"].values()) == group["evaluated"]
        assert group["hidden_states"] == group["decoded"] == group["evaluated"]
        assert group["wrong_at_first_token"] == sum(
            row.get("correct_prefix") == 0 for row in mine)
        assert group["certificate_violations"] == 0
        assert group["decode_disagreements"] == 0
    assert groups["cloze"]["missing"] == {"checkpoint: no PEFT adapter": 1}
    assert sum(group["early_stops"] for group in groups.values()) > 0
    assert all(any(group["outcomes"][name] for group in groups.values())
               for name in ("complete", "teacher_prefers_other", "margin_lost"))
    text = markdown_tables(rows)
    widths = [{line.count("|") for line in block.splitlines()}
              for block in text.split("\n\n") if block.startswith("|")]
    assert len(widths) == 3 and all(len(width) == 1 for width in widths)
    print("PASS toy: certified <= correct = greedy prefix on 24 items; table:\n")
    print("\n".join("    " + line for line in text.splitlines()) + "\n")


# ---------------------------------------------------------------------------
# Tiny Transformers models through the trainer's validation relay
# ---------------------------------------------------------------------------

def tiny_models(vocab=64, length=256):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM
    from transformers.models.qwen3_5.configuration_qwen3_5 import (
        Qwen3_5TextConfig)
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM

    common = dict(vocab_size=vocab, hidden_size=32, intermediate_size=64,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=8,
                  max_position_embeddings=length, pad_token_id=0, eos_token_id=1,
                  bos_token_id=2, tie_word_embeddings=False)
    gemma = dict(common, global_head_dim=8, sliding_window=8,
                 hidden_size_per_layer_input=0, num_kv_shared_layers=0)
    mixed = ["sliding_attention", "sliding_attention", "full_attention",
             "full_attention"]
    yield "qwen3", Qwen3ForCausalLM(Qwen3Config(
        **common, num_hidden_layers=4, layer_types=["full_attention"] * 4))
    yield "qwen3_5 hybrid", Qwen3_5ForCausalLM(Qwen3_5TextConfig(
        **common, num_hidden_layers=4, linear_conv_kernel_dim=4,
        linear_key_head_dim=8, linear_value_head_dim=8,
        linear_num_key_heads=2, linear_num_value_heads=4,
        layer_types=["linear_attention", "full_attention"] * 2))
    yield "gemma4", Gemma4ForCausalLM(Gemma4TextConfig(
        **gemma, num_hidden_layers=4, layer_types=mixed,
        final_logit_softcapping=30.0))
    yield "gemma4 shared K/V", Gemma4ForCausalLM(Gemma4TextConfig(
        **{**gemma, "num_kv_shared_layers": 2}, num_hidden_layers=8))
    yield "gemma4 per-layer inputs", Gemma4ForCausalLM(Gemma4TextConfig(
        **{**gemma, "hidden_size_per_layer_input": 4}, num_hidden_layers=4,
        layer_types=mixed))


def adapted_model(model, size=0.05):
    from peft import LoraConfig, get_peft_model

    targets = [name for name, module in model.named_modules()
               if ".layers." in name and isinstance(module, torch.nn.Linear)]
    peft = get_peft_model(model, LoraConfig(
        r=2, lora_alpha=4, target_modules=targets, bias="none"))
    for name, parameter in peft.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=size)
    return peft


def tiny_pairs():
    """One aligned item: 5 prefix, 6 passage, 7 question and 6 target tokens."""
    from selfupdate.masking import AlignedPair

    prefix, passage = [3, 4, 5, 6, 7], [20, 21, 22, 23, 24, 25]
    tail = [8, 9, 10, 11, 12, 13, 14, 30, 31, 32, 33, 34, 35]
    slots = prefix + passage + tail
    flow = AlignedPair("tiny", slots, slots, slice(11, 24), slice(11, 24),
                       slice(18, 24), slice(18, 24), t_privileged=[(5, 11)])
    removal = AlignedPair("tiny", slots, prefix + tail, slice(11, 24),
                          slice(5, 18), slice(18, 24), slice(12, 18), 6)
    return flow, removal


def check_stack(name, model):
    from selfupdate.config import ExperimentConfig
    from selfupdate.eval import error_transport_relay as relay
    from selfupdate.eval.error_transport_relay import (
        block_summary, decode_until_mismatch, lost_margin_attribution,
        pair_view, readout, relay_error_transport_eval, removed_pair,
        summarize_trace, trace_item)
    from selfupdate.train.blocks import BlockStack
    from selfupdate.train.online_v4 import _relay_segment

    peft = adapted_model(model)
    peft.eval()
    stack = BlockStack(peft.get_base_model())
    stack.freeze_non_blocks()
    before = {key: value.clone() for key, value in peft.state_dict().items()}
    cfg, device = ExperimentConfig(), torch.device("cpu")
    flow, removal = tiny_pairs()
    teacher = pair_view(cfg, flow, device)
    natural = pair_view(cfg, removed_pair(removal), device)
    for view in (teacher, natural):
        trace = trace_item(cfg, stack, peft.disable_adapter, teacher, view, device)
        assert trace.reconstruction_error() < 2e-5
        assert float(trace.teacher_replay.max()) < 2e-5
        assert float(trace.initial.abs().max()) == 0.
        # The last boundary is the state the existing relay hands to its tail.
        final = _relay_segment(cfg, stack, view.ds, [view.cohort], device,
                               range(1, stack.n_layers + 1), None)[0]["h"]
        final = view.cohort.gather_query_inputs(
            stack.loss_view(stack.n_layers, final))[0]
        close(trace.student_final, final, 2e-5)
        decisions, readout_error = readout(stack, trace)
        assert readout_error < 1e-5
        split = lost_margin_attribution(stack, trace, decisions, 2, rtol=1e-3)
        close(split.input + sum(split.local) + sum(split.context)
              + split.replay + split.quadrature, split.total, 1e-5)
        close(split.total, decisions.winner_change[2]
              - decisions.target_change[2], 1e-4)
        assert split.converged
        item = summarize_trace(trace, readout_error)
        assert item.norms["total"].shape == (stack.n_layers, len(trace.target))
        summary = block_summary([item, item])
        assert len(summary) == stack.n_layers
        assert all(row["local"] > 0 for row in summary)
        assert all(row["context"] > 0 for row in summary[1:])
        # A recurrent first block reads the same masked embeddings in both
        # contexts; an attention block has its own K/V projections.
        same = view is teacher and stack.layer_types[0] == "linear_attention"
        assert (summary[0]["context"] == 0) is same
    # Control: a teacher replay that keeps the passage masked must fail, and
    # the closing sum cannot see it.
    visible, relay._uncensored = relay._uncensored, lambda _s, _l, held: held
    try:
        blind = trace_item(cfg, stack, peft.disable_adapter, teacher, teacher,
                           device)
    finally:
        relay._uncensored = visible
    assert float(blind.teacher_replay.max()) > 1e-2
    assert blind.reconstruction_error() < 2e-5
    # The deployment decode walks the same prefix as the relay readout.
    answer = natural.ds.pairs[0].t_answer
    ids = natural.ds.pairs[0].teacher_ids
    greedy = int(decisions.student_top[0])
    steered = trace_item(cfg, stack, peft.disable_adapter,
                         *(pair_view(cfg, steer(pair, greedy), device)
                           for pair in (flow, removed_pair(removal))), device)
    rows, _ = readout(stack, steered)
    emitted = decode_until_mismatch(
        peft, stack.text_config, ids[:answer.start], rows.target.tolist(), device)
    assert rows.correct_prefix >= 1
    assert len(emitted) == min(rows.correct_prefix + 1, len(rows.target))
    assert rows.certified_prefix <= rows.correct_prefix
    # An untrained student on an uncensored prompt has nothing to transport.
    intact = pair_view(cfg, replace(flow, t_privileged=[]), device)
    with peft.disable_adapter():
        idle = trace_item(cfg, stack, None, intact, intact, device)
    assert max(float(row_norms(res.total).max() / res.scale.max())
               for res in idle.residuals) < 2e-5
    # student_refresh changes c_T alone: the total and transport are untouched.
    cfg.train.v4_kv_source = "student_refresh"
    refreshed = trace_item(cfg, stack, peft.disable_adapter, teacher, natural,
                           device)
    slots = trace_item(cfg, stack, peft.disable_adapter, teacher, teacher, device)
    with peft.disable_adapter():
        same_a = trace_item(cfg, stack, None, teacher, natural, device)
        cfg.train.v4_kv_source = "teacher_frozen"
        same_b = trace_item(cfg, stack, None, teacher, natural, device)
    # Without an adapter the refreshed and the frozen K/V coincide.
    for one, two in zip(same_a.residuals, same_b.residuals):
        close(one.context, two.context, 1e-6)
        close(one.local, two.local, 1e-6)
    for old, new in zip(trace.residuals, refreshed.residuals):
        close(old.total, new.total, 1e-6)
        close(old.local + old.context, new.local + new.context, 1e-5)
    # With masked slots, block 1 then projects the same embeddings twice.
    close(slots.residuals[0].context, 0., 1e-6)
    # Held K/V leave the key and value adapters of attention blocks untrained.
    for index, link in enumerate(trace.links):
        adapters = {key: value for key, value in peft.named_parameters()
                    if f".layers.{index}." in key and "lora_B" in key}
        for value in adapters.values():
            value.requires_grad_(True)
        out = link.block(link.teacher_input, link.student_context)
        grads = torch.autograd.grad(out.sum(), list(adapters.values()),
                                    allow_unused=True)
        for key, grad in zip(adapters, grads):
            assert (grad is None) == (".k_proj." in key or ".v_proj." in key)
        for value in adapters.values():
            value.requires_grad_(False)
    # The trainer-side entry logs one detached row and restores the modes.
    peft.train()
    logged = []
    relay_error_transport_eval(
        cfg, stack, teacher.ds, device,
        SimpleNamespace(log=lambda **row: logged.append(row)), 3,
        peft.disable_adapter, [0])
    row, = logged
    json.dumps(row)
    assert row["evaluation_only"] and not row["used_for_backward"]
    assert row["optimizer_weight"] == 0.0 and row["epoch"] == 3
    assert row["provenance"][0]["teacher_censored_keys"] == [[5, 11]]
    assert natural.cohort.keep.all()
    assert row["provenance"][0]["last_boundary"] == "post_final_norm"
    assert all(module.training for module in peft.modules())
    assert all(p.grad is None for p in peft.parameters())
    assert all(torch.equal(value, before[key])
               for key, value in peft.state_dict().items())
    print(f"PASS stack {name}: relay identity "
          f"{trace.reconstruction_error():.0e}, teacher replay "
          f"{float(trace.teacher_replay.max()):.0e}, readout, decode, "
          "parameters and modes unchanged")


def steer(pair, token):
    """Put the student's own first token at the head of the target."""
    ids = list(pair.teacher_ids)
    ids[pair.t_answer.start] = token
    return replace(pair, teacher_ids=ids, student_ids=ids)


def check_stacks():
    torch.manual_seed(17)
    for name, model in tiny_models():
        check_stack(name, model)


# ---------------------------------------------------------------------------
# The training entry point, single process
# ---------------------------------------------------------------------------

def index_only_cache(folder, records, tokenizer):
    """The trainer's own cache format with spans and answer ids, no states."""
    from selfupdate.chatfmt import adapt_records
    from selfupdate.masking import ContextMasker, SegmentedExample
    from selfupdate.teacher.cache import TeacherCache, TeacherCacheWriter

    writer = TeacherCacheWriter(folder / "cache", "tiny")
    masker = ContextMasker(tokenizer, keep_privileged=True)
    for record in adapt_records(records, tokenizer):
        answer = [*tokenizer.encode(record["answer_text"],
                                    add_special_tokens=False),
                  tokenizer.eos_token_id]
        pair = masker.build(SegmentedExample.from_record(record),
                            answer_ids=answer)
        writer.add(pair.example_id, {}, {
            "A": pair.aligned_len, "t0": pair.t_aligned.start,
            "s0": pair.s_aligned.start, "position_gap": pair.position_gap,
            "n_teacher": len(pair.teacher_ids)}, extra={"answer_ids": answer})
    writer.finalize()
    return TeacherCache(folder / "cache")


def train_tiny(folder, name, tokenizer, cache, items):
    """``train_online_v4`` for two epochs, the model set up as the runtime does.

    Stubbed: the two recall and standard-benchmark batteries,
    ``_epoch_zero_telemetry`` and ``_epoch_end_telemetry``, which generate
    text and read CUDA memory counters.  Everything else is the trainer's
    code: cohorts, online teacher capture, local steps, AdamW, telemetry,
    validation relay and the diagnostic hook.  ``gpu_corpus`` is named
    because the ``auto`` residency asks CUDA for its free memory.
    """
    from selfupdate.config import ExperimentConfig
    from selfupdate.train import online_v4
    from selfupdate.train.blocks import BlockStack
    from selfupdate.train.lora import attach_lora
    from selfupdate.train.validate import validate_knob_schedule
    from selfupdate.utils.runlog import RunLog

    cfg = ExperimentConfig()
    cfg.model.device = "cpu"
    cfg.data.examples_path = str(folder / "examples.jsonl")
    cfg.train.lora.enabled = True
    cfg.train.lora.r, cfg.train.lora.alpha = 2, 4
    cfg.train.epochs, cfg.train.micro_batch, cfg.train.lr = 2, 2, 1e-2
    cfg.train.v4_teacher_source = "online"
    cfg.train.v4_loop_order = "item_major"
    cfg.train.v4_teacher_residency = "gpu_corpus"
    cfg.train.v4_optimizer = "adam"
    cfg.train.v4_relay_every_cohorts = 1
    assert cfg.train.v4_error_transport_items == 0
    if items:
        cfg.train.v4_error_transport_items = items
    validate_knob_schedule(cfg)

    torch.manual_seed(23)
    model = dict(tiny_models(vocab=len(tokenizer), length=4096))["qwen3"]
    peft = attach_lora(model, cfg.train.lora)
    model = peft.get_base_model()
    model.train()
    stack = BlockStack(model)
    stack.freeze_non_blocks()
    start = {key: value.clone() for key, value in peft.state_dict().items()}

    batteries = ("_epoch_zero_telemetry", "_epoch_end_telemetry")
    real = {key: getattr(online_v4, key) for key in batteries}
    online_v4._epoch_zero_telemetry = lambda *_a, **_k: None
    online_v4._epoch_end_telemetry = lambda *_a, baseline, **_k: baseline
    log = RunLog(folder / name)
    try:
        stopped, _ = online_v4.train_online_v4(
            cfg, stack, tokenizer, log, cache, peft_model=peft)
    finally:
        log.close()
        for key, value in real.items():
            setattr(online_v4, key, value)
    assert not stopped
    assert all(module.training for module in model.modules())
    weights = peft.state_dict()
    assert any(not torch.equal(value, start[key])
               for key, value in weights.items()), "training moved nothing"
    rows = [json.loads(line) for line in
            (folder / name / "metrics.jsonl").open(encoding="utf-8")]
    return rows, weights, torch.random.get_rng_state()


def numbers(value):
    """Every number inside a logged row."""
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, list):
        for part in value:
            yield from numbers(part)
    elif isinstance(value, (int, float)):
        yield value


def trained_values(rows):
    """What the trainer itself reports about losses, gradients and updates."""
    names = {
        "v4_epoch": ("layer_losses", "token_events", "physical_writes"),
        "v4_gradient_norm": ("grad_norms",),
        "teacher_output_eval": ("CE_eval_loss", "KL_eval_loss"),
        "student_trajectory_eval": ("CE_eval_loss", "KL_eval_loss"),
        "parameter_delta": ("per_layer_absolute_l2",),
    }
    return [(row["kind"], row["epoch"], [row[key] for key in names[row["kind"]]])
            for row in rows if row["kind"] in names]


def check_trainer():
    source = ROOT / "data/combined/examples_v5rs_window.jsonl"
    everything = [json.loads(line) for line in source.open(encoding="utf-8")]
    records = [next(r for r in everything if r["kind"] == kind
                    and r["corpus"] == corpus)
               for kind in ("cloze", "next") for corpus in ("mach", "quij")]
    tokenizer = tiny_tokenizer(records)
    with tempfile.TemporaryDirectory() as raw:
        folder = Path(raw)
        write_jsonl(folder / "examples.jsonl", records)
        cache = index_only_cache(folder, records, tokenizer)
        rows, weights, rng = train_tiny(folder, "on", tokenizer, cache, 2)
        plain, plain_weights, plain_rng = train_tiny(
            folder, "off", tokenizer, cache, 0)

    kinds = [row["kind"] for row in rows]
    at = [i for i, kind in enumerate(kinds) if kind == "error_transport_eval"]
    assert [rows[i]["epoch"] for i in at] == [1, 2]
    for i in at:
        row = rows[i]
        assert kinds[i - 1] == "student_trajectory_eval"
        assert rows[i - 1]["epoch"] == row["epoch"]
        assert row["evaluation_only"] and not row["used_for_backward"]
        assert row["optimizer_weight"] == 0.
        assert len(row["provenance"]) == 2 and len(row["blocks"]) == 4
        assert all(math.isfinite(value) for value in numbers(row))
        assert all(block["local"] > 0 for block in row["blocks"])
        assert max(block["max_reconstruction_error"]
                   for block in row["blocks"]) < 1e-4
        assert max(block["max_teacher_replay_error"]
                   for block in row["blocks"]) < 1e-4
    assert "error_transport_eval" not in [row["kind"] for row in plain]
    assert [k for k in kinds if k != "error_transport_eval"] == [
        row["kind"] for row in plain]
    assert weights.keys() == plain_weights.keys()
    assert all(torch.equal(value, plain_weights[key])
               for key, value in weights.items())
    assert torch.equal(rng, plain_rng)
    values = trained_values(rows)
    assert len(values) >= 10 and values == trained_values(plain)
    print("PASS trainer: one error-transport row per relay epoch with the knob "
          "at 2, none at 0; weights, RNG state and logged losses identical")


# ---------------------------------------------------------------------------
# The user command on a saved tiny checkpoint
# ---------------------------------------------------------------------------

def tiny_tokenizer(records):
    """Characters of the records and corpora, plus the chat markers."""
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    text = "".join(str(value) for record in records for value in record.values())
    corpora = (ROOT / "data/poem/raw.txt", ROOT / "data/quijote/raw_ch4.txt")
    text += "".join(path.read_text(encoding="utf-8") for path in corpora)
    special = ["<unk>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    vocab = {token: i for i, token in enumerate(special + sorted(set(text)))}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), "isolated")
    raw.decoder = decoders.Fuse()
    return PreTrainedTokenizerFast(
        tokenizer_object=raw, unk_token="<unk>", eos_token="<|im_end|>",
        additional_special_tokens=special[1:])


def recited_record(model, tokenizer, record):
    """The teacher's own greedy text as a target, and as a recorded response."""
    from selfupdate.chatfmt import adapt_records

    prompt = adapt_records([record], tokenizer)[0]
    ids = sum((tokenizer.encode(prompt[name], add_special_tokens=False)
               for name in ("shared_prefix", "privileged", "shared_mid")), [])
    out = model.generate(torch.tensor([ids]), max_new_tokens=10, do_sample=False,
                         eos_token_id=None, pad_token_id=0)[0, len(ids):]
    text = tokenizer.decode(out)
    return ({**record, "example_id": record["example_id"] + "-recited",
             "answer_text": text},
            {"example_id": record["example_id"], "prompt_token_ids": ids,
             "token_ids": out.tolist(), "answer_text": text,
             "stop_token_id": tokenizer.eos_token_id})


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                            for row in rows), encoding="utf-8")


def save_tiny_checkpoint(folder, model, tokenizer, records):
    """Base model, adapter, examples and recorded responses in one folder."""
    model.eval().save_pretrained(folder / "base")
    tokenizer.save_pretrained(folder / "base")
    pairs = [recited_record(model, tokenizer, record) for record in records]
    adapted_model(model, size=0.3).save_pretrained(folder / "adapter")
    write_jsonl(folder / "examples.jsonl", [*records, *(r for r, _ in pairs)])
    write_jsonl(folder / "responses.jsonl", [response for _, response in pairs])


def run_command(folder, name, *extra):
    """One report run; returns the exit status, the report and its items."""
    out = folder / name
    env = {**os.environ, "SELFUPDATE_CPU_THREADS": "1", "HF_HUB_OFFLINE": "1",
           "TQDM_DISABLE": "1", "TRANSFORMERS_VERBOSITY": "error"}
    done = subprocess.run(
        [sys.executable, str(ROOT / "scripts/error_transport_report.py"),
         "--model", str(folder / "base"),
         "--examples", str(folder / "examples.jsonl"),
         "--device", "cpu", "--per-kind", "4", "--out", str(out), *extra],
        env=env, text=True, capture_output=True)
    assert (out / "report.json").is_file(), done.stderr[-2000:]
    items = [json.loads(line)
             for line in (out / "items.jsonl").open(encoding="utf-8")]
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["evaluation_only"] and report["optimizer_weight"] == 0.
    assert report["status"] == done.returncode, done.stderr[-2000:]
    assert "First wrong token by task" in (out / "report.md").read_text(
        encoding="utf-8")
    return done.returncode, report, items


def check_trained_report(folder, records):
    """A complete run: every requested measurement on every item."""
    status, report, items = run_command(
        folder, "trained", "--adapter", str(folder / "adapter"))
    assert status == 0 and report["provenance"]["adapter_sha256"]
    assert sorted(row["example_id"] for row in items) == sorted(
        record["example_id"] + suffix for record in records
        for suffix in ("", "-recited"))
    assert all(all(row["evidence"].values()) for row in items)
    assert report["checks"]["max_reconstruction_error"] < 1e-4
    assert report["checks"]["decode_disagreements"] == 0
    own = [row for row in items if row["example_id"].endswith("recited")]
    lost = [row["first_wrong"] for row in own if row["outcome"] == "margin_lost"]
    assert lost and all(row["outcome"] != "teacher_prefers_other" for row in own)
    for wrong in lost:
        parts = wrong["attribution"]
        assert parts["converged"]
        close(parts["input"] + parts["local_fit"] + parts["context"]
              + parts["remainder"], wrong["lost_margin"], 1e-4)
    return report, items


def check_command():
    source = ROOT / "data/combined/examples_v5rs_window.jsonl"
    everything = [json.loads(line) for line in source.open(encoding="utf-8")]
    records = [next(r for r in everything if r["kind"] == kind
                    and r["corpus"] == corpus)
               for kind in ("cloze", "next") for corpus in ("mach", "quij")]
    tokenizer = tiny_tokenizer(records)
    torch.manual_seed(5)
    models = dict(tiny_models(vocab=len(tokenizer), length=4096))
    with tempfile.TemporaryDirectory() as raw:
        for family in ("qwen3_5 hybrid", "gemma4", "qwen3"):
            folder = Path(raw) / family.replace(" ", "_")
            folder.mkdir()
            save_tiny_checkpoint(folder, models[family], tokenizer, records)
            report, items = check_trained_report(folder, records)
            assert set(report["tasks"]) == {"cloze", "next"}
            assert len(report["blocks"]) == 4
        adapter = ("--adapter", str(folder / "adapter"))

        status, zero, _ = run_command(
            folder, "zero", "--epoch-zero", "--student-view", "flow")
        assert status == 0 and zero["provenance"]["student"] == "epoch_zero"

        status, short, light = run_command(folder, "light", *adapter,
                                           "--logits-only")
        assert status == 0 and not short["blocks"]
        assert short["tasks"]["next"]["hidden_states"] == 0
        for row, other in zip(items, light):
            close(row["mean_kl"], other["mean_kl"], 2e-5)
            for name in ("canonical_tokens", "certified_prefix",
                         "correct_prefix", "outcome"):
                assert row[name] == other[name]
            if row["first_wrong"]:
                assert (row["first_wrong"]["student_token"]
                        == other["first_wrong"]["student_token"])

        # The recorded v6 prompts are the same prompts under this tokenizer.
        ids = [record["example_id"] for record in records]
        status, replayed, again = run_command(
            folder, "recorded", *adapter, "--responses",
            str(folder / "responses.jsonl"), "--ids", *ids)
        assert status == 0
        assert replayed["provenance"]["prompt_source"] == "recorded_teacher_prompt"
        by_id = {row["example_id"]: row for row in items}
        for row in again:
            other = by_id[row["example_id"]]
            assert row["canonical_tokens"] == other["canonical_tokens"]
            close(row["mean_kl"], other["mean_kl"], 2e-5)

        status, absent, rows = run_command(
            folder, "absent", "--adapter", str(folder / "nowhere"))
        assert status == 2 and absent["tasks"]["cloze"]["evaluated"] == 0
        assert all(not row["evidence"]["logits"] and row["missing"]
                   for row in rows)

        status, _, rows = run_command(folder, "ids", *adapter, "--ids", ids[0],
                                      "not-an-id")
        assert status == 2 and len(rows) == 2
        assert rows[1]["missing"] == ["example: id not in the example file"]
    print("PASS command: hybrid, soft-capped and plain checkpoints, epoch zero, "
          "logits only, recorded prompts, missing checkpoint and unknown id")


GROUPS = {
    "fixtures": (check_affine_chain, check_cancelling_residuals,
                 check_context_shift, check_point_jacobian_is_no_bound,
                 check_two_logit_readout, check_random_readouts,
                 check_nan_is_never_hidden, check_validation),
    "toy": (check_toy_identity, check_toy_separation, check_toy_capture_errors,
            check_toy_path_integral, check_toy_bounds,
            check_toy_prefix_and_table),
    "stack": (check_stacks,),
    "trainer": (check_trainer,),
    "command": (check_command,),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", choices=sorted(GROUPS))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("SELFUPDATE_CPU_THREADS", "2")))
    for name, checks in GROUPS.items():
        if args.only in (None, name):
            for check in checks:
                check()


if __name__ == "__main__":
    main()
