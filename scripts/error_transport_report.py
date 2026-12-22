#!/usr/bin/env python
r"""Error transport and first wrong token of a saved checkpoint.

Evaluation-only replay of a small fixed item set.  The teacher is the base
model with the passage visible; the student is the same model with the saved
adapter and the passage removed.  Both condition on the canonical target.

    PY=/tmp/$USER/selfupdate-venv/bin/python
    $PY scripts/error_transport_report.py --model Qwen/Qwen3-0.6B \
        --adapter runs/<run>/checkpoint --per-kind 8 \
        --out runs/<run>/error_transport

Repeat with ``--epoch-zero`` in place of ``--adapter`` for the untrained
reference on the same items.  Staged v4.6 runs need the serving collation of
``scripts/merge_v4_adapters.py`` first.  ``--responses`` takes the recorded v6
teacher prompts; without it the prompts are rendered from the example
segments, as in pipeline v4.6.

Exit status: 0 complete, 1 a numerical check failed, 2 evidence is missing.
The report is written in every case.  Conventions: docs/hidden_loss.md and
docs/training_pipeline_v4.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from selfupdate.utils.env import cap_cpu_threads  # noqa: E402

cap_cpu_threads()

import torch  # noqa: E402

from selfupdate.chatfmt import adapt_records, stop_token_id  # noqa: E402
from selfupdate.config import ExperimentConfig  # noqa: E402
from selfupdate.eval.error_transport import (  # noqa: E402
    EVALUATION_ONLY, NUMBER_STATUS, DecisionRows, decision_rows,
    worst)
from selfupdate.eval.error_transport_relay import (  # noqa: E402
    TraceSummary, block_summary, decode_until_mismatch,
    lost_margin_attribution, pair_view, readout, removed_pair,
    summarize_trace, trace_item)
from selfupdate.eval.first_wrong_token import (  # noqa: E402
    item_row, markdown_tables, summarize)
from selfupdate.masking import (  # noqa: E402
    AlignedPair, ContextMasker, SegmentedExample)
from selfupdate.train.blocks import BlockStack  # noqa: E402
from selfupdate.train.runtime import load_causal_lm  # noqa: E402

from trainv6 import (CORPUS_PATHS, build_items, canonical_target,  # noqa: E402
                     corpus_lines, load_jsonl)

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16}
# Declared precision of the reconstruction, relative to the state norm.
TOLERANCE = {"float32": 1e-4, "bfloat16": 5e-2}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="base model id or path")
    student = ap.add_mutually_exclusive_group(required=True)
    student.add_argument("--adapter", type=Path, help="saved PEFT checkpoint")
    student.add_argument("--epoch-zero", action="store_true",
                         help="untrained network as the student")
    ap.add_argument("--examples", type=Path,
                    default=ROOT / "data/combined/examples_v5rs_window.jsonl")
    ap.add_argument("--responses", type=Path,
                    help="v6 response JSONL with the recorded prompt ids")
    ap.add_argument("--kinds", nargs="+", default=["cloze", "next"])
    ap.add_argument("--per-kind", type=int, default=8,
                    help="evenly spaced items per task")
    ap.add_argument("--ids", nargs="+", help="explicit example ids")
    ap.add_argument("--student-view", choices=("removed", "flow"),
                    default="removed",
                    help="natural passage-removed prompt, or the v4.6 relay "
                         "with masked passage slots")
    ap.add_argument("--kv-source", choices=("teacher_frozen", "student_refresh"),
                    default="teacher_frozen",
                    help="training context c_T, as train.v4_kv_source")
    ap.add_argument("--logits-only", action="store_true",
                    help="table without hidden-state attribution")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available()
                    else "cpu", help="'auto' spreads the model (logits only)")
    ap.add_argument("--dtype", choices=sorted(DTYPES))
    ap.add_argument("--tolerance", type=float,
                    help="declared reconstruction precision")
    ap.add_argument("--nodes", type=int, default=4)
    ap.add_argument("--max-nodes", type=int, default=64)
    ap.add_argument("--rtol", type=float, default=1e-2,
                    help="accepted quadrature error of an attribution")
    ap.add_argument("--out", type=Path, help="report directory")
    args = ap.parse_args(argv)
    if args.per_kind <= 0 or args.nodes <= 0 or args.max_nodes < args.nodes:
        ap.error("--per-kind and --nodes must be positive, --max-nodes >= --nodes")
    if args.device == "auto" and not args.logits_only:
        ap.error("--device auto requires --logits-only")
    if args.logits_only and args.student_view == "flow":
        ap.error("the flow view exists only in the hidden-state relay")
    if args.dtype is None:
        args.dtype = "float32" if args.device == "cpu" else "bfloat16"
    if args.tolerance is None:
        args.tolerance = TOLERANCE[args.dtype]
    return args


# ---------------------------------------------------------------------------
# Items: canonical target, teacher prompt, student prompt
# ---------------------------------------------------------------------------

def select_records(records: list[dict], args) -> list[dict]:
    """A deterministic, evenly spaced panel; unknown ids stay visible."""
    if args.ids:
        known = {record["example_id"]: record for record in records}
        return [known.get(example_id, {"example_id": example_id,
                                       "kind": "unknown", "absent": True})
                for example_id in args.ids]
    chosen = []
    for kind in args.kinds:
        group = [r for r in records if r.get("kind", "recite") == kind]
        step = max(1, len(group) // args.per_kind)
        chosen.extend(group[::step][:args.per_kind])
    return chosen


@dataclass
class PreparedItem:
    teacher: AlignedPair      # passage slots present, passage range declared
    student: AlignedPair      # the removed prompt in its own coordinates


def canonical_text(record: dict) -> str:
    if record.get("answer_text"):
        return record["answer_text"]
    lines = {name: corpus_lines(ROOT / path)
             for name, path in CORPUS_PATHS.items()}
    return canonical_target(record, lines)


def from_segments(record: dict, tokenizer) -> PreparedItem:
    """v4.6 rendering: segment-wise tokenization of the stored example."""
    target = tokenizer.encode(canonical_text(record), add_special_tokens=False)
    example = replace(SegmentedExample.from_record(record), answer="")
    slots = ContextMasker(tokenizer, keep_privileged=True).build(
        replace(example, student_stub=""), answer_ids=target)
    removal = ContextMasker(tokenizer).build(example, answer_ids=target)
    return PreparedItem(slots, removed_pair(removal))


def from_recorded(item: dict) -> PreparedItem:
    """v6 rendering: recorded teacher prompt, retokenized after removal."""
    target = item["canonical_ids"]

    def pair(prompt, start, passage):
        ids = list(prompt) + list(target)
        aligned = slice(start, len(ids))
        answer = slice(len(prompt), len(ids))
        return AlignedPair(item["example_id"], ids, ids, aligned, aligned,
                           answer, answer, t_privileged=passage)

    start, stop = item["passage_start"], item["passage_stop"]
    return PreparedItem(pair(item["prompt_ids"], stop, [(start, stop)]),
                        pair(item["censored_ids"], start, []))


# ---------------------------------------------------------------------------
# Model and per-item evaluation
# ---------------------------------------------------------------------------

@dataclass
class Student:
    model: Any
    stack: BlockStack
    adapters_off: Any         # None for the untrained reference
    stop_id: int
    device: torch.device
    cfg: ExperimentConfig


def load_student(args, stop_id: int) -> Student:
    kw = {"device_map": "auto"} if args.device == "auto" else {}
    model = load_causal_lm(args.model, dtype=DTYPES[args.dtype], **kw)
    if args.device != "auto":
        model.to(args.device)
    adapters_off = None
    if args.adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(args.adapter))
        adapters_off = model.disable_adapter
    model.eval().requires_grad_(False)
    base = model.get_base_model() if args.adapter else model
    cfg = ExperimentConfig()
    cfg.train.v4_kv_source = args.kv_source
    stack = BlockStack(base)
    return Student(model, stack, adapters_off, stop_id,
                   next(stack.embed_tokens.parameters()).device, cfg)


@torch.no_grad()
def forward_decisions(student: Student, item: PreparedItem) -> DecisionRows:
    """Teacher and student logits from the ordinary model forward."""
    def rows(pair):
        count = pair.t_answer.stop - pair.t_answer.start
        logits = student.model(
            input_ids=torch.tensor([pair.teacher_ids], device=student.device),
            use_cache=False, logits_to_keep=count + 1).logits
        return logits[0, -count - 1:-1]

    z_s = rows(item.student)
    if student.adapters_off is None:
        z_t = rows(item.teacher)
    else:
        with student.adapters_off():
            z_t = rows(item.teacher)
    target = item.teacher.teacher_ids[item.teacher.t_answer]
    return decision_rows(z_t, z_s, torch.tensor(target, device=z_t.device))


def evaluate_item(args, student: Student, record: dict, item: PreparedItem
                  ) -> tuple[dict, TraceSummary | None]:
    missing, trace, summary, attribution = [], None, None, None
    if not args.logits_only:
        teacher = pair_view(student.cfg, item.teacher, student.device)
        view = (teacher if args.student_view == "flow"
                else pair_view(student.cfg, item.student, student.device))
        try:
            trace = trace_item(student.cfg, student.stack,
                               student.adapters_off, teacher, view,
                               student.device)
        except NotImplementedError as exc:
            missing.append(f"hidden states: {exc}")
    if trace is not None:
        decisions, readout_error = readout(student.stack, trace)
        summary = summarize_trace(trace, readout_error)
    elif args.student_view == "removed":
        decisions = forward_decisions(student, item)
    else:
        return item_row(record["example_id"], record.get("kind", "recite"),
                        corpus=record.get("corpus"), missing=missing), None

    emitted = None
    if args.student_view == "removed":
        answer = item.student.t_answer
        emitted = decode_until_mismatch(
            student.model, student.stack.text_config,
            item.student.teacher_ids[:answer.start],
            item.student.teacher_ids[answer], student.device)
    prefix = decisions.correct_prefix
    if (trace is not None and prefix < len(decisions.target)
            and float(decisions.teacher_margin[prefix]) > 0):
        attribution = lost_margin_attribution(
            student.stack, trace, decisions, prefix, nodes=args.nodes,
            max_nodes=args.max_nodes, rtol=args.rtol)
        if not attribution.converged:
            missing.append("attribution: quadrature error above --rtol")
    row = item_row(record["example_id"], record.get("kind", "recite"),
                   corpus=record.get("corpus"), decisions=decisions,
                   stop_id=student.stop_id, emitted=emitted,
                   hidden=trace is not None, attribution=attribution,
                   missing=missing)
    return row, summary


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def _sha256(path: Path | None) -> str | None:
    if path is None or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _commit() -> str | None:
    done = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                          capture_output=True)
    return done.stdout.strip() or None


def provenance(args, records) -> dict:
    return {
        "model": args.model,
        "student": "epoch_zero" if args.epoch_zero else str(args.adapter),
        "adapter_sha256": _sha256(
            args.adapter and args.adapter / "adapter_model.safetensors"),
        "examples": str(args.examples), "examples_sha256": _sha256(args.examples),
        "responses": args.responses and str(args.responses),
        "responses_sha256": _sha256(args.responses),
        "prompt_source": ("recorded_teacher_prompt" if args.responses
                          else "rendered_segments"),
        "student_view": args.student_view, "kv_source": args.kv_source,
        "device": args.device, "dtype": args.dtype,
        "declared_tolerance": args.tolerance,
        "nodes": args.nodes, "max_nodes": args.max_nodes, "rtol": args.rtol,
        "example_ids": [record["example_id"] for record in records],
        "source_commit": _commit(), "torch": torch.__version__,
        "number_status": NUMBER_STATUS,
    }


def block_table(blocks: list[dict]) -> str:
    names = ("total", "transported", "context", "local", "budget",
             "median_secant_gain", "max_reconstruction_error",
             "max_teacher_replay_error")
    lines = ["| block | total | transported | context | local fit "
             "| norm budget | gain | reconstruction | teacher replay |",
             "|---:|" + "---:|" * len(names)]
    lines += [f"| {row['block']} | " + " | ".join(
        f"{row[name]:.1e}" if name.startswith("max") else f"{row[name]:.4f}"
        for name in names) + " |" for row in blocks]
    return "\n".join(lines)


def write_report(args, records, rows, traces: list[TraceSummary]) -> int:
    blocks = block_summary(traces) if traces else []
    groups = summarize(rows)
    checks = {
        **{f"max_{name}": (worst(getattr(trace, name) for trace in traces)
                           if traces else None)
           for name in ("reconstruction_error", "teacher_replay_error",
                        "readout_error")},
        "certificate_violations": sum(
            group["certificate_violations"] for group in groups.values()),
        "decode_disagreements": sum(
            group["decode_disagreements"] for group in groups.values()),
    }
    failed = checks["certificate_violations"] > 0 or any(
        checks[name] is not None and not checks[name] <= args.tolerance
        for name in ("max_reconstruction_error", "max_teacher_replay_error",
                     "max_readout_error"))
    missing = any(row["missing"] for row in rows)
    status = 1 if failed else 2 if missing else 0
    payload = {"kind": "error_transport_report", "status": status,
               **EVALUATION_ONLY, "checks": checks,
               "provenance": provenance(args, records),
               "tasks": groups, "blocks": blocks,
               "item_contexts": [trace.provenance for trace in traces]}
    text = "\n\n".join([
        "# Error transport and first wrong token",
        f"Student: `{payload['provenance']['student']}` on `{args.model}`, "
        f"{args.student_view} view, {args.dtype}.  Evaluation only.",
        markdown_tables(rows).rstrip(),
        "### Boundary residuals by block",
        "RMS over all decision rows, relative to the teacher state norm.  "
        "The norm budget bounds the total for these rows; the gain is the "
        "median secant gain.  The last block includes the final norm.",
        block_table(blocks) if blocks else "No hidden-state evidence.",
        "### Numerical checks",
        "\n".join(
            f"- {name}: " + (f"{value:.2e}" if isinstance(value, float)
                             else "not measured" if value is None
                             else str(value))
            for name, value in checks.items())
        + f"\n- declared tolerance: {args.tolerance}"
        + f"\n- result: {'FAIL' if failed else 'PASS'}",
    ]) + "\n"
    print(text)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "report.md").write_text(text, encoding="utf-8")
        (args.out / "report.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8")
        with (args.out / "items.jsonl").open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return status


def main(argv=None) -> int:
    args = parse_args(argv)
    records = select_records(load_jsonl(args.examples), args)
    if not args.ids:
        empty = set(args.kinds) - {r.get("kind", "recite") for r in records}
        if empty:
            raise SystemExit(
                f"no items of kind {sorted(empty)} in {args.examples}")

    def absent(record, *reasons):
        return item_row(record["example_id"], record.get("kind", "recite"),
                        corpus=record.get("corpus"), missing=reasons)

    if args.adapter and not (args.adapter / "adapter_config.json").is_file():
        reason = f"checkpoint: no PEFT adapter at {args.adapter}"
        return write_report(
            args, records, [absent(r, reason) for r in records], [])

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    recorded, stop_id = None, stop_token_id(tokenizer)
    if args.responses:
        items, stop_id = build_items(args.examples, args.responses, tokenizer)
        recorded = {item["example_id"]: item for item in items}
    student = load_student(args, stop_id)

    rows, traces = [], []
    for record in records:
        if record.get("absent"):
            rows.append(absent(record, "example: id not in the example file"))
            continue
        try:
            if recorded is None:
                item = from_segments(adapt_records([record], tokenizer)[0],
                                     tokenizer)
            elif record["example_id"] in recorded:
                item = from_recorded(recorded[record["example_id"]])
            else:
                rows.append(absent(record, "prompt: no recorded response"))
                continue
        except ValueError as exc:
            rows.append(absent(record, f"canonical target: {exc}"))
            continue
        row, trace = evaluate_item(args, student, record, item)
        if row.get("first_wrong"):
            row["first_wrong"]["text"] = {
                name: tokenizer.decode([row["first_wrong"][f"{name}_token"]])
                for name in ("canonical", "student", "teacher")}
        rows.append(row)
        if trace is not None:
            traces.append(trace)
        print(f"{record['example_id']}: "
              f"{row.get('correct_prefix', '-')}/{row.get('canonical_tokens', '-')}",
              file=sys.stderr, flush=True)
    return write_report(args, records, rows, traces)


if __name__ == "__main__":
    raise SystemExit(main())
