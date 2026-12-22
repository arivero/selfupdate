#!/usr/bin/env python
"""CPU check of the associative-memory statements in the documentation.

Random isotropic keys and values; no model is loaded.  It supports section 7
of docs/related_work_distillation_libraries.md and the key-drift note of
docs/layerwise_runtime_learning_proposal_astra_max.md.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch

from selfupdate.eval.error_transport import decision_rows

D = torch.float64


def sphere(rng, count, width):
    rows = torch.randn(count, width, generator=rng, dtype=D)
    return rows / rows.norm(dim=1, keepdim=True)


def margins(readout, values, drifted=None):
    """Decoding margins of stored rows, and their survival under drift."""
    clean = readout @ values.T
    moved = clean if drifted is None else drifted @ values.T
    return decision_rows(clean, moved, torch.arange(len(values)))


def check_fit_and_margin(rng):
    """A rank-32 linear memory: best squared fit against decoding margin."""
    rank, width = 32, 512
    print("| associations | relative squared error | 1 - r/F | margin > 0 |")
    print("|---:|---:|---:|---:|")
    seen = {}
    for count in (32, 128, 512, 2048):
        keys, values = sphere(rng, count, rank), sphere(rng, count, width)
        fitted = keys @ torch.linalg.lstsq(keys, values).solution
        error = float((fitted - values).square().sum() / values.square().sum())
        good = float((margins(fitted, values).teacher_margin > 0).double().mean())
        expected = max(0., 1 - rank / count)
        print(f"| {count} | {error:.2f} | {expected:.2f} | {good:.0%} |")
        assert abs(error - expected) < 0.02
        seen[count] = good
    assert seen[32] == seen[128] == 1. and seen[2048] < 0.5


def check_closed_form_mlp(rng):
    """Garcia et al.: ``B = sum v phi(k)^T`` on random gated features.

    Normalized as in their Lemma B.2, so ``phi(k) . phi(z)`` estimates
    ``(k . z)^2``.  Their Equation (7) prints a smaller overall scale, which
    leaves decoding unchanged.
    """
    width, features = 64, 2048
    left, gate = (torch.randn(features, width, generator=rng, dtype=D)
                  for _ in range(2))

    def phi(rows):
        return (rows @ left.T) * (rows @ gate.T) / math.sqrt(features)

    worst = []
    for count in (256, 2048):
        keys, values = sphere(rng, count, width), sphere(rng, count, width)
        output = phi(keys) @ (values.T @ phi(keys)).T
        kernel = phi(keys) @ phi(keys).T
        assert float((output - kernel @ values).abs().max()) < 1e-12
        worst.append(float(margins(output, values).teacher_margin.min()))
    assert worst[0] > 0 > worst[1]
    print("PASS closed-form gated MLP, width 64 and 2048 features: smallest "
          f"margin {worst[0]:.2f} with 256 facts, {worst[1]:.2f} with 2048")


def check_key_drift(rng):
    """The proposed survival statistic, on the memory with 128 associations."""
    keys, values = sphere(rng, 128, 32), sphere(rng, 128, 512)
    memory = torch.linalg.lstsq(keys, values).solution
    print("| relative key drift | margin survives | certified |")
    print("|---:|---:|---:|")
    survival = []
    for size in (0., 0.25, 0.5, 1., 2.):
        drifted = keys + size * sphere(rng, 128, 32)
        rows = margins(keys @ memory, values, drifted @ memory)
        assert bool((rows.teacher_margin > 0).all())
        assert not bool((rows.certified & ~rows.correct).any())
        survival.append(float(rows.correct.double().mean()))
        print(f"| {size:.2f} | {survival[-1]:.0%} | "
              f"{float(rows.certified.double().mean()):.0%} |")
    assert survival[0] == 1. and survival[-1] < 0.5
    assert all(a >= b for a, b in zip(survival, survival[1:]))


def main() -> None:
    torch.set_num_threads(2)
    rng = torch.Generator().manual_seed(0)
    check_fit_and_margin(rng)
    check_closed_form_mlp(rng)
    check_key_drift(rng)
    print("associative-margin CPU self-check: PASS")


if __name__ == "__main__":
    main()
