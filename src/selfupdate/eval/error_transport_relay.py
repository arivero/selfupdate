"""Collect error-transport terms from the v4.6 student-trajectory relay.

The realized student states come from the trainer's own validation walk
(``_relay_segment``), taken one block at a time.  Teacher states, targets,
query rows and masks come from the functions that feed local training
(``_online_teacher_capture``, ``_V4Cohort``, ``_FrozenKV``).  This module adds
the held-context re-evaluations and hands everything to ``error_transport``.

Two student views share the teacher side:

* ``flow``: passage slots kept and masked, teacher positions (the v4.6 relay);
* ``removed``: passage tokens deleted, natural positions (deployment).

One item, one resident process and one device at a time.  Everything runs in
evaluation mode on detached tensors.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass, replace
from functools import partial
from types import SimpleNamespace
from typing import Any, Sequence

import torch

from ..masking import AlignedPair
from ..train.blocks import NO_PREPARED_ATTENTION_MASK
from ..train.online_v4 import (_FrozenKV, _FrozenSharedKV,
                               _online_teacher_capture, _relay_boundary_h,
                               _relay_payload, _relay_segment, _V4Cohort,
                               _v4_layer_type)
from .error_transport import (EVALUATION_ONLY, NUMBER_STATUS, BoundaryResiduals,
                              ChainLink, DecisionRows, FunctionalAttribution,
                              attribute_functional, boundary_residuals,
                              decision_rows, row_norms, secant_budget,
                              teacher_replay_error, worst)


@dataclass
class RelayView:
    """One item in one coordinate system, in the trainer's own types."""

    ds: Any
    cohort: _V4Cohort


def pair_view(cfg, pair: AlignedPair, device) -> RelayView:
    """View of a pair whose passage keys, if any, are masked in place."""
    length = len(pair.teacher_ids)
    ds = SimpleNamespace(pairs=[pair], cache=SimpleNamespace(
        span=lambda _example_id: {"n_teacher": length}))
    return RelayView(ds, _V4Cohort(cfg, ds, [0], device))


def removed_pair(pair: AlignedPair) -> AlignedPair:
    """The student sequence of a removal pair as its own coordinate system."""
    ids = list(pair.student_ids)
    return AlignedPair(
        example_id=pair.example_id, teacher_ids=ids, student_ids=ids,
        t_aligned=pair.s_aligned, s_aligned=pair.s_aligned,
        t_answer=pair.s_answer, s_answer=pair.s_answer)


# ---------------------------------------------------------------------------
# One block with everything but its query rows held fixed
# ---------------------------------------------------------------------------

@dataclass
class HeldContext:
    """All that a block reads besides the query rows.

    Attention blocks hold full-sequence K/V, including the K/V of the query
    rows themselves, as ``_FrozenKV`` does in local training.  Recurrent mixers
    have no K/V; they hold the input rows outside the query set, and the query
    rows then pass through the mixer jointly.
    """

    qpos: torch.Tensor
    kv: _FrozenKV | _FrozenSharedKV | None = None
    mask: torch.Tensor | None = None
    per_layer_input: torch.Tensor | None = None
    full_inputs: torch.Tensor | None = None
    keep: torch.Tensor | None = None


def run_rows(stack, layer: int, rows: torch.Tensor,
             context: HeldContext) -> torch.Tensor:
    """``S_layer(rows; context)`` on ``[Q, H]``; post-norm at the last block."""
    if context.full_inputs is not None:
        length = context.full_inputs.shape[1]
        full = context.full_inputs.index_copy(1, context.qpos[0], rows[None])
        positions = torch.arange(length, device=rows.device)[None]
        out = stack.run_block(
            layer, full, stack.rope(full, positions), position_ids=positions,
            flow_keep=context.keep, causal_length=length)
        out = out.index_select(1, context.qpos[0])
    else:
        shared = isinstance(context.kv, _FrozenSharedKV)
        out = stack.run_block(
            layer, rows[None], stack.rope(rows[None], context.qpos),
            position_ids=context.qpos,
            past_key_values=None if shared else context.kv,
            shared_kv_states=context.kv.states if shared else None,
            use_cache=False, prepared_attention_mask=context.mask,
            per_layer_input=context.per_layer_input)
    return stack.loss_view(layer, out)[0]


def _window(stack, layer_type: str) -> int | None:
    if layer_type not in ("sliding_attention", "chunked_attention"):
        return None
    return (getattr(stack.text_config, "sliding_window", None)
            or getattr(stack.text_config, "attention_chunk_size", None))


@torch.no_grad()
def hold_context(stack, layer: int, cohort: _V4Cohort, full: torch.Tensor,
                 per_layer: torch.Tensor | None, shared_kv, adapters
                 ) -> HeldContext:
    """Record the context of ``layer`` from its full input ``[1, T, H]``."""
    layer_type = _v4_layer_type(stack, layer)
    if layer_type == "linear_attention":
        return HeldContext(cohort.qpos_dev, full_inputs=full,
                           keep=cohort.keep.to(full.device))
    ple = None if per_layer is None else per_layer[:, :, layer - 1]
    if stack.is_kv_shared_layer(layer):
        kv = shared_kv
    else:
        kv = _FrozenKV()
        positions = torch.arange(cohort.T, device=full.device)[None]
        with adapters():
            stack.run_block(
                layer, full, stack.rope(full, positions),
                position_ids=positions, past_key_values=kv, use_cache=True,
                prepared_attention_mask=NO_PREPARED_ATTENTION_MASK,
                per_layer_input=ple)
        kv.recording = False
    return HeldContext(
        cohort.qpos_dev, kv=kv,
        mask=cohort.additive_mask(full.dtype, _window(stack, layer_type)),
        per_layer_input=(None if ple is None
                         else cohort.gather_query_inputs(ple)))


def _uncensored(stack, layer: int, context: HeldContext) -> HeldContext:
    """The same context with the passage visible, for the teacher replay."""
    if context.full_inputs is not None:
        return replace(context, keep=torch.ones_like(context.keep))
    keys = torch.arange(context.mask.shape[-1], device=context.qpos.device)
    allowed = keys[None, None, :] <= context.qpos[:, :, None]
    window = _window(stack, _v4_layer_type(stack, layer))
    if window:
        allowed &= keys[None, None, :] > context.qpos[:, :, None] - int(window)
    mask = torch.zeros_like(context.mask)
    return replace(context, mask=mask.masked_fill(
        ~allowed[:, None], torch.finfo(mask.dtype).min))


# ---------------------------------------------------------------------------
# One item through every block
# ---------------------------------------------------------------------------

@dataclass
class RelayTrace:
    """Realized chain of one item at its query rows."""

    links: list[ChainLink]
    teacher_replay: torch.Tensor        # [L, Q] relative error
    teacher_final: torch.Tensor         # t_L rows, post-norm
    student_final: torch.Tensor         # h_L rows, post-norm
    decision_index: torch.Tensor        # rows predicting canonical tokens
    target: torch.Tensor
    provenance: dict

    @property
    def initial(self) -> torch.Tensor:
        first = self.links[0]
        return first.student_input.double() - first.teacher_input.double()

    @property
    def residuals(self) -> list[BoundaryResiduals]:
        return [link.residuals for link in self.links]

    def reconstruction_error(self) -> float:
        return worst(float(res.reconstruction_error().max())
                     for res in self.residuals)


def refuse_unsupported(cfg, stack) -> None:
    """Raise where the held-context identity has no defined terms."""
    if getattr(stack, "needs_deepseek_masks", False) or stack.hc_mult > 1:
        raise NotImplementedError(
            "error transport has no held context for compressed attention "
            "or multi-stream boundaries")
    if cfg.train.v4_context_source != "teacher_uncensored":
        raise NotImplementedError(
            "the identity is based at the uncensored teacher input; "
            f"v4_context_source={cfg.train.v4_context_source!r} is not")


@torch.no_grad()
def trace_item(cfg, stack, adapters_off, teacher: RelayView,
               student: RelayView, device) -> RelayTrace:
    """Run teacher and student once and evaluate every endpoint difference.

    ``adapters_off`` is PEFT's ``disable_adapter`` or ``None`` when the student
    is the base network (epoch zero).
    """
    refuse_unsupported(cfg, stack)
    if stack.model.training:
        raise RuntimeError("error transport requires evaluation mode")
    frozen = adapters_off or contextlib.nullcontext
    refresh = cfg.train.v4_kv_source == "student_refresh"
    layers = range(1, stack.n_layers + 1)
    t_cohort, s_cohort = teacher.cohort, student.cohort
    t_ids = t_cohort.teacher_ids.to(device)
    s_ids = torch.tensor([student.ds.pairs[s_cohort.indices[0]].student_ids],
                         device=device)
    aligned = t_ids.gather(1, t_cohort.qpos_dev)
    if not torch.equal(aligned, s_ids.gather(1, s_cohort.qpos_dev)):
        raise ValueError("teacher and student query rows hold different tokens")

    capture = _online_teacher_capture(
        cfg, stack, adapters_off, t_cohort, layers, device, stack.n_layers)
    t_ple, s_ple = stack.per_layer_inputs(t_ids), stack.per_layer_inputs(s_ids)
    hidden, shared = _relay_boundary_h(
        cfg, stack, student.ds, s_cohort, None, 0, device)
    payload = _relay_payload(hidden, shared)

    links, teacher_replay, refreshed_kv = [], [], {}
    for layer in layers:
        block = partial(run_rows, stack, layer)
        t_full = capture["inputs"].pop(layer).to(device)
        s_full = payload["h"].to(device)
        s_shared = t_shared = None
        if stack.is_kv_shared_layer(layer):
            layer_type = _v4_layer_type(stack, layer)
            s_shared = _FrozenSharedKV(layer_type, *(
                part.to(device) for part in payload["shared_kv"][layer_type]))
            t_shared = capture["shared_kv"][layer]
        recorded = t_context = hold_context(
            stack, layer, t_cohort, t_full, t_ple, t_shared, frozen)
        if refresh:
            # As in training: adapters-on K/V of the same teacher inputs, and
            # for a shared consumer those of its producer block.
            if t_shared is not None:
                source = refreshed_kv[stack.shared_kv_source(layer)]
                t_shared = _FrozenSharedKV(
                    layer_type, source.keys, source.values)
            t_context = hold_context(stack, layer, t_cohort, t_full, t_ple,
                                     t_shared, contextlib.nullcontext)
            refreshed_kv[layer] = t_context.kv
        s_context = hold_context(stack, layer, s_cohort, s_full, s_ple,
                                 s_shared, contextlib.nullcontext)

        payload = _relay_segment(
            cfg, stack, student.ds, [s_cohort], device,
            range(layer, layer + 1), {0: payload})[0]
        t_input = t_cohort.gather_query_inputs(t_full)[0]
        s_input = s_cohort.gather_query_inputs(s_full)[0]
        t_output = capture["targets"].pop(layer)[0]
        s_output = s_cohort.gather_query_inputs(
            stack.loss_view(layer, payload["h"].to(device)))[0]
        with frozen():
            teacher_replay.append(teacher_replay_error(
                block, t_input, t_output, _uncensored(stack, layer, recorded)))
        links.append(ChainLink(
            block=block, teacher_input=t_input, student_input=s_input,
            student_context=s_context, residuals=boundary_residuals(
                block, teacher_input=t_input, student_input=s_input,
                teacher_output=t_output, student_output=s_output,
                teacher_context=t_context, student_context=s_context)))

    return RelayTrace(
        links=links, teacher_replay=torch.stack(teacher_replay),
        teacher_final=t_output, student_final=s_output,
        decision_index=s_cohort.eval_rows[0].to(device),
        target=s_cohort.eval_ids[0].to(device),
        provenance=_provenance(cfg, teacher, student, adapters_off))


def _provenance(cfg, teacher: RelayView, student: RelayView,
                adapters_off) -> dict:
    t_cohort, s_cohort = teacher.cohort, student.cohort

    def span(cohort):
        return [int(cohort.qpos[0, 0]), int(cohort.qpos[0, -1]) + 1]

    def masked(cohort):
        """Censored key ranges ``[start, stop)`` of the one item."""
        edges = torch.cat([torch.ones(1, dtype=torch.bool), cohort.keep[0],
                           torch.ones(1, dtype=torch.bool)]).int().diff()
        return [[int(a), int(b)] for a, b in zip(
            (edges < 0).nonzero()[:, 0], (edges > 0).nonzero()[:, 0])]

    return {
        "example_id": t_cohort.example_ids[0],
        "teacher_state": "adapters_off_uncensored_full_sequence",
        "teacher_kv": ("adapters_on_projections_of_teacher_inputs"
                       if cfg.train.v4_kv_source == "student_refresh" else
                       "adapters_off_projections_of_teacher_inputs"),
        "student_state": "relay_segment_from_embedding",
        "student_kv": ("adapters_on" if adapters_off else "base_network")
                      + "_projections_of_realized_student_states",
        "student_positions": ("teacher_slots" if student is teacher
                              else "natural_passage_removed"),
        "last_boundary": "post_final_norm",
        "teacher_tokens": t_cohort.T,
        "teacher_censored_keys": masked(t_cohort),
        "student_tokens": s_cohort.T,
        "student_censored_keys": masked(s_cohort),
        "teacher_query_rows": span(t_cohort),
        "student_query_rows": span(s_cohort),
        "decisions": len(s_cohort.eval_ids[0]),
    }


# ---------------------------------------------------------------------------
# Frozen readout of a trace
# ---------------------------------------------------------------------------

@torch.no_grad()
def readout(stack, trace: RelayTrace,
            chunk_rows: int = 16) -> tuple[DecisionRows, float]:
    """Decisions through the frozen head, and the error of ``dz = W delta_L``.

    The second value is the largest entry of ``(z_S - z_T) - W delta_L`` over
    the largest logit.  A head bias cancels.  A monotone final soft cap leaves
    every argmax statement unchanged; the KL refers to uncapped logits.
    """
    weight = stack.lm_head.weight
    parts, errors = [], []
    for index, target in zip(trace.decision_index.split(chunk_rows),
                             trace.target.split(chunk_rows)):
        t_rows, s_rows = trace.teacher_final[index], trace.student_final[index]
        z_t, z_s = (stack.lm_head(rows.to(weight)).double()
                    for rows in (t_rows, s_rows))
        parts.append(decision_rows(z_t, z_s, target.to(z_t.device)))
        delta = (s_rows.double() - t_rows.double()).to(weight)
        gap = (z_s - z_t) - torch.nn.functional.linear(delta, weight).double()
        errors.append(float(gap.abs().max() / z_t.abs().max()))
    return DecisionRows.concatenate(parts), worst(errors)


def lost_margin_attribution(stack, trace: RelayTrace, decisions: DecisionRows,
                            index: int, **quadrature) -> FunctionalAttribution:
    """Sources of ``dz[student token] - dz[canonical token]`` at one decision."""
    weight = stack.lm_head.weight
    direction = (weight[decisions.student_top[index]].double()
                 - weight[decisions.target[index]].double())
    covector = torch.zeros_like(trace.student_final, dtype=torch.float64)
    covector[trace.decision_index[index]] = direction.to(covector.device)
    return attribute_functional(trace.links, covector, **quadrature)


@torch.no_grad()
def decode_until_mismatch(model, text_config, prompt_ids: Sequence[int],
                          target: Sequence[int], device) -> list[int]:
    """Cached greedy decode through the ordinary model forward.

    Natural positions, stopped at the first token that leaves ``target``.
    """
    from transformers import DynamicCache

    cache = DynamicCache(config=text_config)
    step, emitted = list(prompt_ids), []
    for wanted in target:
        logits = model(input_ids=torch.tensor([step], device=device),
                       past_key_values=cache, use_cache=True,
                       logits_to_keep=1).logits
        emitted.append(int(logits[0, -1].argmax()))
        if emitted[-1] != int(wanted):
            break
        step = [emitted[-1]]
    return emitted


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------

@dataclass
class TraceSummary:
    """What a report keeps of one item: norms on the CPU, no states or K/V."""

    norms: dict[str, torch.Tensor]      # [L, decisions]
    reconstruction_error: float
    teacher_replay_error: float
    readout_error: float
    provenance: dict


@torch.no_grad()
def summarize_trace(trace: RelayTrace, readout_error: float) -> TraceSummary:
    """Reduce a trace to per-decision norms, relative to ``|t_i|``."""
    states = [link.teacher_input for link in trace.links[1:]]
    states.append(trace.teacher_final)
    size = torch.stack([row_norms(state) for state in states])
    bounds, gains = secant_budget(trace.initial, trace.residuals)
    norms = {name: torch.stack([row_norms(getattr(res, name))
                                for res in trace.residuals]) / size
             for name in ("total", "transported", "context", "local")}
    norms.update(
        budget=bounds / size, gain=gains, teacher_replay=trace.teacher_replay,
        reconstruction=torch.stack([res.reconstruction_error()
                                    for res in trace.residuals]))
    return TraceSummary(
        norms={name: value[:, trace.decision_index].cpu()
               for name, value in norms.items()},
        reconstruction_error=trace.reconstruction_error(),
        teacher_replay_error=float(trace.teacher_replay.max()),
        readout_error=readout_error, provenance=trace.provenance)


def block_summary(items: Sequence[TraceSummary]) -> list[dict]:
    """Per-boundary values over all decision rows of all items."""
    merged = {name: torch.cat([item.norms[name] for item in items], dim=1)
              for name in items[0].norms}
    return [{
        "block": i + 1,
        **{name: float(merged[name][i].square().mean().sqrt())
           for name in ("total", "transported", "context", "local", "budget")},
        "median_secant_gain": float(merged["gain"][i].median()),
        "max_reconstruction_error": float(merged["reconstruction"][i].max()),
        "max_teacher_replay_error": float(merged["teacher_replay"][i].max()),
    } for i in range(len(merged["total"]))]


def relay_error_transport_eval(cfg, stack, ds, device, log, epoch: int,
                               adapters_off, indices: Sequence[int]) -> None:
    """Log the diagnostic for existing training items on the live relay.

    Same dataset, coordinates and flow censorship as
    ``_student_trajectory_eval``; one item at a time, single resident process.
    """
    if cfg.train.v4_stage >= 0:
        raise NotImplementedError(
            "error transport needs every block in one resident process")
    started = time.monotonic()
    items, decisions = [], []
    modes = [(module, module.training) for module in stack.model.modules()]
    stack.model.eval()
    try:
        for index in indices:
            view = RelayView(ds, _V4Cohort(cfg, ds, [index], device))
            trace = trace_item(cfg, stack, adapters_off, view, view, device)
            rows, error = readout(stack, trace)
            items.append(summarize_trace(trace, error))
            decisions.append(rows)
    finally:
        for module, mode in modes:
            module.training = mode
    log.log(
        kind="error_transport_eval", epoch=epoch,
        blocks=block_summary(items),
        max_readout_error=worst(item.readout_error for item in items),
        certified_prefix=[rows.certified_prefix for rows in decisions],
        correct_prefix=[rows.correct_prefix for rows in decisions],
        provenance=[item.provenance for item in items],
        number_status=NUMBER_STATUS,
        seconds=round(time.monotonic() - started, 3),
        **EVALUATION_ONLY)


def after_student_trajectory(cfg, stack, ds, device, log, epoch: int,
                             adapters_off) -> None:
    """Trainer hook: the first ``v4_error_transport_items`` items, or nothing."""
    count = min(cfg.train.v4_error_transport_items, len(ds.pairs))
    if count:
        relay_error_transport_eval(cfg, stack, ds, device, log, epoch,
                                   adapters_off, range(count))
