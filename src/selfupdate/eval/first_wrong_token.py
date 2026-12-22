"""First-wrong-token rows and tables for passage-removed greedy decoding.

Each requested item gives one JSON row, evaluated or not, so coverage is part
of the result.  Until the first mismatch the student has emitted exactly the
canonical prefix; the teacher and student logits at that decision therefore
condition on the same tokens.  Certified and correct prefixes, and the case of
a correct token whose sufficient inequality fails, are counted separately.
"""

from __future__ import annotations

from collections import Counter
from statistics import median
from typing import Sequence

from .error_transport import (EVALUATION_ONLY, DecisionRows,
                              FunctionalAttribution)

SCHEMA = "first_wrong_token_v1"
OUTCOMES = ("complete", "teacher_prefers_other", "margin_lost")


def item_row(example_id: str, kind: str, *, corpus: str | None = None,
             decisions: DecisionRows | None = None,
             stop_id: int | None = None,
             emitted: Sequence[int] | None = None, hidden: bool = False,
             attribution: FunctionalAttribution | None = None,
             missing: Sequence[str] = ()) -> dict:
    """One table row.

    ``decisions`` holds the teacher/student comparison on the canonical
    continuation.  ``emitted`` is an independent greedy decode, stopped at its
    first mismatch.  ``hidden`` records that paired states and K/V were
    evaluated, and ``attribution`` splits the margin lost at the first wrong
    token.  ``missing`` names requested evidence that could not be produced.
    """
    row = {
        "schema": SCHEMA, "example_id": example_id, "kind": kind,
        "corpus": corpus, "missing": list(missing),
        "evidence": {"logits": decisions is not None,
                     "decode": emitted is not None, "hidden": hidden},
        **EVALUATION_ONLY,
    }
    if decisions is None:
        return row
    length = len(decisions.target)
    prefix, certified = decisions.correct_prefix, decisions.certified_prefix
    row.update(
        canonical_tokens=length,
        certified_prefix=certified,
        correct_prefix=prefix,
        correct_uncertified=int((~decisions.certified[:prefix]).sum()),
        mean_kl=_number(decisions.kl.mean()),
        mean_kl_bound=_number(decisions.kl_bound_range.mean()),
        outcome="complete", first_wrong=None)
    if emitted is not None:
        decoded = 0
        for token, wanted in zip(emitted, decisions.target.tolist()):
            if token != wanted:
                break
            decoded += 1
        row.update(decoded_prefix=decoded, decode_agrees=decoded == prefix)
    if prefix == length:
        return row

    at = {name: getattr(decisions, name)[prefix] for name in (
        "target", "student_top", "teacher_top", "teacher_margin",
        "student_margin", "change_range", "target_change", "winner_change",
        "teacher_margin_over_winner")}
    row["outcome"] = ("margin_lost" if float(at["teacher_margin"]) > 0
                      else "teacher_prefers_other")
    row["first_wrong"] = {
        "index": prefix,
        "canonical_token": int(at["target"]),
        "student_token": int(at["student_top"]),
        "teacher_token": int(at["teacher_top"]),
        "early_stop": stop_id is not None and int(at["student_top"]) == stop_id,
        "teacher_margin": _number(at["teacher_margin"]),
        "teacher_margin_over_student_token": _number(
            at["teacher_margin_over_winner"]),
        "student_margin": _number(at["student_margin"]),
        "change_range": _number(at["change_range"]),
        "canonical_logit_change": _number(at["target_change"]),
        "student_token_logit_change": _number(at["winner_change"]),
        "lost_margin": _number(at["winner_change"] - at["target_change"]),
        "attribution": _attribution(attribution),
    }
    return row


def _number(value) -> float:
    return round(float(value), 6)


def _attribution(source: FunctionalAttribution | None) -> dict | None:
    if source is None:
        return None
    blocks = sorted(
        range(len(source.local)), reverse=True,
        key=lambda i: abs(source.local[i]) + abs(source.context[i]))
    return {
        "input": _number(source.input),
        "local_fit": _number(sum(source.local)),
        "context": _number(sum(source.context)),
        "remainder": _number(source.replay + source.quadrature),
        "converged": source.converged,
        "largest_blocks": [
            {"block": i + 1, "local_fit": _number(source.local[i]),
             "context": _number(source.context[i])} for i in blocks[:3]],
    }


# ---------------------------------------------------------------------------
# Tables by task type
# ---------------------------------------------------------------------------

def summarize(rows: Sequence[dict]) -> dict[str, dict]:
    """Aggregate item rows by task; tasks are never pooled."""
    return {kind: _summary([row for row in rows if row["kind"] == kind])
            for kind in sorted({row["kind"] for row in rows})}


def _summary(rows: list[dict]) -> dict:
    seen = [row for row in rows if row["evidence"]["logits"]]
    wrong = [row for row in seen if row["first_wrong"]]
    lost = [row["first_wrong"] for row in wrong
            if row["outcome"] == "margin_lost"]
    split = [entry["attribution"] for entry in lost
             if entry["attribution"] and entry["attribution"]["converged"]]

    def mean(name):
        return sum(row[name] for row in seen) / len(seen) if seen else None

    def middle(entries, name):
        return median(entry[name] for entry in entries) if entries else None

    decoded = [row for row in seen if row["evidence"]["decode"]]
    return {
        "items": len(rows), "evaluated": len(seen), "decoded": len(decoded),
        "hidden_states": sum(row["evidence"]["hidden"] for row in seen),
        "decode_disagreements": sum(not row["decode_agrees"] for row in decoded),
        "certificate_violations": sum(
            row["certified_prefix"] > min(
                row["correct_prefix"],
                row.get("decoded_prefix", row["correct_prefix"]))
            for row in seen),
        "mean_canonical_tokens": mean("canonical_tokens"),
        "mean_certified_prefix": mean("certified_prefix"),
        "mean_correct_prefix": mean("correct_prefix"),
        "correct_decisions": sum(row["correct_prefix"] for row in seen),
        "correct_uncertified": sum(row["correct_uncertified"] for row in seen),
        "outcomes": {name: sum(row["outcome"] == name for row in seen)
                     for name in OUTCOMES},
        "wrong_at_first_token": sum(
            row["first_wrong"]["index"] == 0 for row in wrong),
        "early_stops": sum(row["first_wrong"]["early_stop"] for row in wrong),
        "median_teacher_margin": middle(lost, "teacher_margin"),
        "median_canonical_logit_change": middle(lost, "canonical_logit_change"),
        "median_student_token_logit_change": middle(
            lost, "student_token_logit_change"),
        "median_lost_margin": middle(lost, "lost_margin"),
        "attributed": len(split),
        "median_from_local_fit": middle(split, "local_fit"),
        "median_from_context": middle(split, "context"),
        "missing": dict(Counter(
            reason for row in rows for reason in row["missing"])),
    }


def _cell(value) -> str:
    if value is None:
        return "–"
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def _table(header: Sequence[str], body: Sequence[Sequence]) -> str:
    lines = ["| " + " | ".join(header) + " |",
             "|---|" + "---:|" * (len(header) - 1)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in body]
    return "\n".join(lines)


def markdown_tables(rows: Sequence[dict]) -> str:
    """Prefix lengths, first wrong decisions and missing evidence, by task."""
    groups = summarize(rows)
    prefix = _table(
        ("task", "items", "evaluated", "decoded", "hidden states",
         "canonical tokens", "certified prefix", "correct prefix",
         "whole target", "correct, uncertified"),
        [(kind, g["items"], g["evaluated"], g["decoded"], g["hidden_states"],
          g["mean_canonical_tokens"], g["mean_certified_prefix"],
          g["mean_correct_prefix"], g["outcomes"]["complete"],
          f"{g['correct_uncertified']}/{g['correct_decisions']}")
         for kind, g in groups.items()])
    wrong = _table(
        ("task", "wrong at first token", "teacher prefers another token",
         "margin lost", "early stop", "teacher margin", "canonical logit",
         "student-token logit", "lost margin", "attributed", "from local fit",
         "from context"),
        [(kind, g["wrong_at_first_token"],
          g["outcomes"]["teacher_prefers_other"],
          g["outcomes"]["margin_lost"], g["early_stops"],
          g["median_teacher_margin"], g["median_canonical_logit_change"],
          g["median_student_token_logit_change"], g["median_lost_margin"],
          g["attributed"], g["median_from_local_fit"],
          g["median_from_context"])
         for kind, g in groups.items()])
    missing = [(reason, kind, count) for kind, g in groups.items()
               for reason, count in sorted(g["missing"].items())]
    return "\n\n".join((
        "### Greedy prefix by task",
        "Prefix columns are mean token counts per evaluated item.  The last "
        "column counts decisions inside the correct prefix whose sufficient "
        "inequality fails.",
        prefix,
        "### First wrong token by task",
        "Margin and logit columns are medians over the `margin lost` items; "
        "the last two are medians over the attributed ones and are estimates.",
        wrong,
        "### Missing evidence",
        (_table(("evidence", "task", "items"), missing) if missing
         else "None: every requested item has every requested measurement."),
    )) + "\n"
