#!/usr/bin/env python
"""CPU self-check for the deployed student view (``mask.compaction: remove``).

A focused executable check with no stored fingerprint, on tiny random models:

* ``rows``     a cohort holds every token except the passage, numbered from
               zero, and ``v4_loss_positions: visible`` trains all of them;
* ``teacher``  each row's block input and target are the teacher's states for
               that token in the ordinary prompt, passage included;
* ``student``  the trainer's validation relay is the model's own forward on
               the prompt without the passage;
* ``train``    the trainer runs, changes only its own block's adapters, and
               logs the share of the starting local loss that is left;
* ``loss``     ``row_nmse`` still sees every other row when the first row is a
               thousand times larger, as in pre-norm models; ``nmse`` does not;
* ``solve``    ``solve_block_memory.py`` puts the deployed prompt on the
               teacher's states in every block, leaves base weights alone, and
               its saved adapter reloads to the same model;
* ``sweep``    ``sweep_blocks.py`` never holds more than one block, gives the
               memory that the whole model then shows, and a stopped run ends
               as if it had not been stopped.

Run one group with ``--only NAME``.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import torch

from check_error_transport_cpu import (adapted_model, tiny_models,
                                       tiny_tokenizer, write_jsonl)
from selfupdate.chatfmt import adapt_records
from selfupdate.config import ExperimentConfig
from selfupdate.data.dataset import DistillDataset
from selfupdate.masking import AlignedPair, ContextMasker, SegmentedExample
from selfupdate.teacher.cache import TeacherCache, TeacherCacheWriter
from selfupdate.train import online_v4
from selfupdate.train.blocks import BlockStack
from selfupdate.train.lora import attach_lora
from selfupdate.train.losses import hidden_match
from selfupdate.train.validate import validate_knob_schedule
from selfupdate.utils.runlog import RunLog

FAMILIES = ("qwen3", "qwen3_5 hybrid", "gemma4", "gemma4 per-layer inputs")
CPU = torch.device("cpu")


def config(folder: Path) -> ExperimentConfig:
    cfg = ExperimentConfig()
    cfg.model.device = "cpu"
    cfg.data.examples_path = str(folder / "examples.jsonl")
    cfg.mask.compaction = "remove"
    train = cfg.train
    train.lora.enabled, train.lora.r, train.lora.alpha = True, 2, 4
    train.epochs, train.micro_batch, train.lr = 3, 2, 1e-3
    train.v4_teacher_source = "online"
    train.v4_loop_order = "item_major"
    train.v4_teacher_residency = "gpu_corpus"
    train.v4_optimizer = "adam"
    train.v4_loss_positions = "visible"
    train.v4_relay_every_cohorts = 1
    train.v4_log_loss_left = True
    validate_knob_schedule(cfg)
    return cfg


def dataset(folder: Path):
    """Three Machado items with short answers in the trainer's own format."""
    source = ROOT / "data/combined/examples_v5rs_window.jsonl"
    rows = [json.loads(line) for line in source.open(encoding="utf-8")]
    records = [next(r for r in rows if r["kind"] == kind
                    and r["corpus"] == "mach")
               for kind in ("next", "prev", "cloze")]
    tokenizer = tiny_tokenizer(records)
    write_jsonl(folder / "examples.jsonl", records)
    writer = TeacherCacheWriter(folder / "cache", "tiny")
    masker = ContextMasker(tokenizer)
    for record in adapt_records(records, tokenizer):
        answer = [*tokenizer.encode("La tierra de Alvargonzález",
                                    add_special_tokens=False),
                  tokenizer.eos_token_id]
        pair = masker.build(SegmentedExample.from_record(record),
                            answer_ids=answer)
        writer.add(pair.example_id, {}, {
            "A": pair.aligned_len, "t0": pair.t_aligned.start,
            "s0": pair.s_aligned.start, "position_gap": pair.position_gap,
            "n_teacher": len(pair.teacher_ids)}, extra={"answer_ids": answer})
    writer.finalize()
    cache = TeacherCache(folder / "cache")
    return tokenizer, cache, DistillDataset(
        folder / "examples.jsonl", cache, tokenizer, need_layers=[],
        student_compaction="remove")


def models(tokenizer):
    for name, model in tiny_models(vocab=len(tokenizer), length=4096):
        if name in FAMILIES:
            yield name, model.eval()


def relative_gap(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got - want).norm() / want.norm())


def check_rows(folder: Path) -> None:
    _tokenizer, _cache, ds = dataset(folder)
    cfg = config(folder)
    cohort = online_v4._V4Cohort(cfg, ds, [0, 1, 2], CPU)
    for b, pair in enumerate(ds.pairs):
        length = len(pair.student_ids)
        assert length < len(pair.teacher_ids), "the item has a passage"
        assert cohort.t_len[b] == length
        trained = cohort.qpos[b][cohort.loss_valid[b]].tolist()
        assert trained == list(range(length))
        first_answer = pair.s_answer.start
        assert first_answer - 1 in trained
        assert cohort.eval_ids[b].tolist() == pair.student_ids[first_answer:]
    cfg.train.v4_loss_positions = "answer"
    narrow = online_v4._V4Cohort(cfg, ds, [0], CPU)
    trained = narrow.qpos[0][narrow.loss_valid[0]].tolist()
    assert ds.pairs[0].s_answer.start - 1 not in trained

    # Interleaved passages leave several gaps in the teacher sequence.
    split = AlignedPair("split", list(range(12)), [0, 1, 4, 5, 9, 10, 11],
                        slice(9, 12), slice(4, 7), slice(10, 12), slice(5, 7),
                        t_privileged=[(2, 4), (6, 9)])
    assert online_v4._visible_rows(split) == split.student_ids
    print("PASS rows: every token but the passage is trained, numbered from "
          "zero; `answer` leaves out the token that predicts the first one")


@torch.no_grad()
def check_teacher(folder: Path) -> None:
    tokenizer, _cache, ds = dataset(folder)
    cfg = config(folder)
    for name, model in models(tokenizer):
        stack = BlockStack(model)
        n = stack.n_layers
        cohort = online_v4._V4Cohort(cfg, ds, [0, 1, 2], CPU)
        capture = online_v4._online_teacher_capture(
            cfg, stack, None, cohort, range(1, n + 1), CPU, n)
        worst = 0.0
        for b, pair in enumerate(ds.pairs):
            states = model.model(
                input_ids=torch.tensor([pair.teacher_ids]),
                output_hidden_states=True, use_cache=False).hidden_states
            rows = cohort.source[b, : cohort.t_len[b]]
            assert [pair.teacher_ids[r] for r in rows] == pair.student_ids
            for layer in range(1, n + 1):
                for got, want in (
                        (capture["inputs"][layer], states[layer - 1]),
                        (capture["targets"][layer], states[layer])):
                    worst = max(worst, relative_gap(
                        got[b, : len(rows)], want[0, rows]))
        assert worst < 1e-5, (name, worst)
        print(f"PASS teacher: {name}: inputs and targets are the ordinary "
              f"prompt's states (gap {worst:.0e})")


@torch.no_grad()
def check_student(folder: Path) -> None:
    tokenizer, _cache, ds = dataset(folder)
    cfg = config(folder)
    for name, model in models(tokenizer):
        base = adapted_model(model, size=0.3).get_base_model().eval()
        stack = BlockStack(base)
        cohort = online_v4._V4Cohort(cfg, ds, [0, 1, 2], CPU)
        relay = online_v4._relay_segment(
            cfg, stack, ds, [cohort], CPU, range(1, stack.n_layers + 1), None)
        final = stack.loss_view(stack.n_layers, relay[0]["h"])
        worst = 0.0
        for b, pair in enumerate(ds.pairs):
            deployed = base.model(
                input_ids=torch.tensor([pair.student_ids]),
                use_cache=False).last_hidden_state[0]
            worst = max(worst, relative_gap(
                final[b, : len(pair.student_ids)], deployed))
        assert worst < 1e-5, (name, worst)
        print(f"PASS student: {name}: the relay is the model's forward on "
              f"the prompt without the passage (gap {worst:.0e})")


def check_train(folder: Path) -> None:
    tokenizer, cache, _ds = dataset(folder)
    cfg = config(folder)
    skipped = {key: getattr(online_v4, key) for key in (
        "_epoch_zero_telemetry", "_epoch_end_telemetry")}
    online_v4._epoch_zero_telemetry = lambda *_a, **_k: None
    online_v4._epoch_end_telemetry = lambda *_a, baseline, **_k: baseline
    try:
        for name, model in models(tokenizer):
            torch.manual_seed(23)
            peft = attach_lora(model, cfg.train.lora)
            stack = BlockStack(peft.get_base_model().train())
            stack.freeze_non_blocks()
            run = folder / name.replace(" ", "_")
            log = RunLog(run)
            online_v4.train_online_v4(
                cfg, stack, tokenizer, log, cache, peft_model=peft)
            log.close()
            rows = [json.loads(line) for line in
                    (run / "metrics.jsonl").open(encoding="utf-8")]
            start = next(r for r in rows if r["kind"] == "v4_start_loss")
            epochs = [r for r in rows if r["kind"] == "v4_epoch"]
            relays = [r for r in rows if r["kind"] == "student_trajectory_eval"]
            assert [r["epoch"] for r in relays] == [0, 1, 2, 3]
            for row in epochs:
                for layer, loss in row["layer_losses"].items():
                    left = row["local_loss_left"][layer]
                    assert abs(left * start["layer_losses"][layer]
                               - loss) <= 1e-9 + 1e-6 * loss
            left = [row["local_loss_left_mean"] for row in epochs]
            assert left == sorted(left, reverse=True) and left[-1] < 1, left
            if not name.endswith("inputs"):  # the gate has no such inputs
                gate = online_v4.certify_locality_v4(
                    cfg, stack, tokenizer, cache, folder, items=2,
                    peft_model=peft)
                assert gate["passed"], gate
            print(f"PASS train: {name}: {left[-1]:.3f} of the starting loss "
                  "left after three epochs, no gradient outside a block")
    finally:
        for key, value in skipped.items():
            setattr(online_v4, key, value)


def check_loss(_folder: Path) -> None:
    draw = torch.Generator().manual_seed(5)
    teacher = torch.randn(40, 16, generator=draw)
    student = teacher + 0.1 * torch.randn(40, 16, generator=draw)
    teacher[0] *= 1000.0
    student[0] = teacher[0]
    alone = float(hidden_match(student[1:], teacher[1:], "row_nmse"))
    rows = float(hidden_match(student, teacher, "row_nmse"))
    pooled = float(hidden_match(student, teacher, "nmse"))
    assert abs(rows / alone - 39 / 40) < 1e-4, (rows, alone)
    assert pooled < 1e-3 * alone, (pooled, alone)
    print(f"PASS loss: with one giant first row, row_nmse reads {rows:.1e} "
          f"({alone:.1e} without that row) and nmse {pooled:.1e}")


@torch.no_grad()
def check_solve(folder: Path) -> None:
    """40 deployed tokens against 64 MLP features: every equation is exact."""
    from peft import PeftModel

    from solve_block_memory import save, solve_memory

    draw = torch.Generator().manual_seed(3)
    seen = [0, 1, *range(6, 14)]                    # rows 2 to 5: the passage
    items = [(torch.randint(3, 64, (14,), generator=draw).tolist(), seen)
             for _ in range(4)]
    windows = torch.randint(3, 64, (2, 8), generator=draw)
    for name, model in tiny_models():
        if name not in FAMILIES:
            continue
        model.eval()
        stack = BlockStack(model)
        if name.startswith("gemma4"):
            try:
                solve_memory(stack, items, windows)
            except NotImplementedError:
                print(f"PASS solve: {name}: refused, as documented")
                continue
            raise AssertionError(f"{name} should have been refused")
        untouched = copy.deepcopy(model)
        deltas, _report = solve_memory(
            stack, items, windows, rank=32, protect_weight=0.0, strength=1e-12)
        worst = 0.0
        for ids, rows in items:
            want = untouched.model(
                input_ids=torch.tensor([ids]), output_hidden_states=True,
                use_cache=False).hidden_states
            deltas.on = True
            got = model.model(
                input_ids=torch.tensor([[ids[i] for i in rows]]),
                output_hidden_states=True, use_cache=False).hidden_states
            deltas.on = False
            for layer in range(1, stack.n_layers + 1):
                worst = max(worst, relative_gap(
                    got[layer][0], want[layer][0, rows]))
        assert worst < 1e-3, (name, worst)
        for (key, new), old in zip(model.state_dict().items(),
                                   untouched.state_dict().values()):
            assert torch.equal(new, old), f"{name}: base weight {key} changed"
        deltas.on = True
        probe = torch.tensor([[items[0][0][i] for i in seen]])
        solved = model(input_ids=probe).logits
        deltas.remove()
        target = folder / name.replace(" ", "_")
        save(model, None, deltas, stack.blocks, target)
        loaded = PeftModel.from_pretrained(untouched, target).eval()
        reload_gap = relative_gap(loaded(input_ids=probe).logits, solved)
        assert reload_gap < 1e-5, (name, reload_gap)
        print(f"PASS solve: {name}: the prompt without the passage follows the "
              f"teacher in every block (gap {worst:.0e}), base weights "
              "untouched, saved adapter reloads")


def check_sweep(folder: Path) -> None:
    """One block in memory, compared with the whole model at the end."""
    from peft import PeftModel

    from solve_block_memory import size
    from sweep_blocks import BlockFile, sweep, write_checkpoint

    draw = torch.Generator().manual_seed(3)
    seen = [0, 1, *range(6, 14)]                    # rows 2 to 5: the passage
    items = [(torch.randint(3, 64, (14,), generator=draw).tolist(), seen, 6)
             for _ in range(5)]
    windows = torch.randint(3, 64, (3, 8), generator=draw)
    train = ExperimentConfig().train
    train.lora.r, train.lora.alpha, train.hidden_loss = 4, 8, "row_nmse"
    train.lr, train.epochs, train.micro_batch = 1e-2, 30, 2
    for name, model in tiny_models():
        if name not in FAMILIES:
            continue
        source = folder / name.replace(" ", "_")
        model.eval().save_pretrained(source, max_shard_size="40KB")
        if name.startswith("gemma4"):
            try:
                BlockFile(str(source), torch.float32, CPU)
            except NotImplementedError:
                print(f"PASS sweep: {name}: refused, as documented")
                continue
            raise AssertionError(f"{name} should have been refused")
        file = BlockFile(str(source), torch.float32, CPU)
        blocks, read, real = file.stack.blocks, file.read, []

        def watched(module):
            out = read(module)
            real.append(sum(not next(b.parameters()).is_meta for b in blocks))
            return out

        file.read = watched

        def last_state(whole, ids):
            kept = []
            handle = BlockStack(whole).blocks[-1].register_forward_hook(
                lambda _module, _args, out: kept.append(out))
            with torch.no_grad():
                whole(input_ids=torch.tensor([ids]))
            handle.remove()
            return kept[0][0]

        for method, inputs in (("equation", "own"), ("train", "own"),
                               ("train", "teacher")):
            run = source / f"{method}_{inputs}"
            args = dict(method=method, inputs=inputs, tokens=30, solve_on=2)
            with contextlib.redirect_stdout(io.StringIO()):
                result = sweep(file, items, windows, run, train, **args)
            assert max(real) == 1, f"{name}: {max(real)} blocks in memory"
            assert all(p.is_meta for p in file.model.parameters())
            write_checkpoint(file, run, run / "adapter", str(source))
            taught = PeftModel.from_pretrained(
                copy.deepcopy(model), run / "adapter").eval()
            whole, right = 0.0, []
            for ids, rows, start in items:
                prompt = [ids[i] for i in rows]
                want = last_state(model, ids)[rows]
                got = last_state(taught.get_base_model(), prompt)
                whole += float(((got - want).square().mean(-1)
                                / size(want)).mean()) / len(items)
                with torch.no_grad():
                    said = taught(input_ids=torch.tensor([prompt])).logits
                right += (said[0, start - 1:-1].argmax(-1)
                          == torch.tensor(prompt[start:])).tolist()
            told = result["last_block_miss"]
            assert abs(whole - told) < 1e-3 * whole + 1e-7, (name, whole, told)
            rate = sum(right) / len(right)
            assert abs(rate - result["argmax_rate"]) < 1e-6, (name, rate)
            for late in ("003", "004"):             # stopped after block 2
                (run / f"{late}.safetensors").unlink()
            with contextlib.redirect_stdout(io.StringIO()):
                again = sweep(file, items, windows, run, train, **args)
            assert again.pop("resumed_blocks") == 2
            assert result.pop("resumed_blocks") == 0
            for key in ("read_mb", "highest_memory_gb"):
                del again[key], result[key]
            assert again == result, (name, again, result)
            print(f"PASS sweep: {name}, {method} on {inputs} states: one "
                  f"block in memory; the whole model shows the same error "
                  f"{told:.1e}; a stopped run ends the same")


GROUPS = {"rows": check_rows, "teacher": check_teacher,
          "student": check_student, "train": check_train,
          "loss": check_loss, "solve": check_solve, "sweep": check_sweep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", choices=sorted(GROUPS))
    chosen = parser.parse_args().only
    torch.set_num_threads(2)
    for name, check in GROUPS.items():
        if chosen in (None, name):
            with tempfile.TemporaryDirectory() as raw:
                check(Path(raw))


if __name__ == "__main__":
    main()
