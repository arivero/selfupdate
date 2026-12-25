#!/usr/bin/env python
"""Write the passages into every block by solving one equation per block.

There is no training. From the bottom block up, a ridge equation gives the
change of the MLP output matrix (``down_proj``) that moves the block's output
to the teacher's state on every token the deployed student sees, while ordinary
text keeps its output. The changes are saved as a LoRA adapter on
``down_proj``. Base weights are never written.

Teacher and targets are those of v4.6 with ``mask.compaction: remove`` and
``v4_loss_positions: visible``: the same model with the passage in its prompt,
hidden states only. There is no gradient, no logit and no reference text in the
equations, and all blocks are treated alike. ``--inputs`` sets what a block
reads:

* ``own``      (default) what the solved blocks below it really produce, so one
               sweep corrects the errors it meets on the way up. This is v5's
               input rule. Such a run is not a v4.6 arm.
* ``teacher``  the teacher's states, as in v4.6. The blocks are independent and
               their small errors add up in deployment.

``--start`` puts the sweep on top of a trained adapter and saves both as one.

Build the teacher's answers first, with the same YAML:

    python scripts/build_teacher_cache.py --experiment E.yaml
    python scripts/solve_block_memory.py --experiment E.yaml

The adapter is written to runs/<run_name>_solved/checkpoint, one row per block
and a ``solve_summary`` row to metrics.jsonl next to it. Works for models whose
MLP output is added to the residual stream unchanged (Qwen, Llama); Gemma, MoE
and DeepSeek blocks are refused.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

PROTECT = ("data/eval/wikitext2_val_v1.txt", "data/quijote/pg2000.txt")
WINDOW = 128            # tokens per window of ordinary text


class Deltas:
    """Solved changes of ``down_proj``; they act only while ``on`` is set."""

    def __init__(self, blocks):
        self.on = False
        self.parts: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.keys: list[torch.Tensor] | None = None
        self.handles = [
            block.mlp.down_proj.register_forward_hook(self._hook(L))
            for L, block in enumerate(blocks, 1)]

    def _hook(self, L: int):
        def hook(_module, args, out):
            if self.keys is not None:
                self.keys.append(args[0].detach())
            if self.on and L in self.parts:
                down, up = self.parts[L]
                # The same casts as a PEFT LoRA layer.
                out = (out.float() + (args[0].float() @ down) @ up).to(out.dtype)
            return out
        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


def ridge(rows, strength: float, rank: int):
    """Best rank-``rank`` map from keys to wanted changes.

    ``rows`` yields (keys [n, m], changes [n, H], weight per row [n]).
    Returns ``down`` [m, r] and ``up`` [r, H].
    """
    gram = cross = None
    for keys, change, weight in rows:
        root = weight.double().sqrt()[:, None]
        keys, change = keys.double() * root, change.double() * root
        gram = keys.T @ keys if gram is None else gram.add_(keys.T @ keys)
        cross = keys.T @ change if cross is None else cross.add_(keys.T @ change)
    gram.diagonal().add_(strength * gram.diagonal().mean())
    full = torch.cholesky_solve(cross, torch.linalg.cholesky(gram))
    # Reduced-rank regression: keep the output directions that explain most of
    # the fitted change, in the metric of the same equation.
    keep = torch.linalg.eigh(full.T @ (gram @ full))[1][:, -rank:]
    return (full @ keep).float(), keep.T.float()


def size(state: torch.Tensor) -> torch.Tensor:
    """Mean square of every row; errors count relative to it, as the next
    block's normalization sees them. The floor only touches all-zero rows,
    such as a padding token's."""
    square = state.float().square().mean(-1)
    return square.clamp_min(1e-3 * square.median()).clamp_min(1e-12)


def supported(stack) -> None:
    for L, block in enumerate(stack.blocks, 1):
        if not hasattr(getattr(block, "mlp", None), "down_proj"):
            raise NotImplementedError(f"block {L} has no mlp.down_proj")
        if hasattr(block, "post_feedforward_layernorm"):
            raise NotImplementedError(
                f"block {L} normalizes its MLP output, so the change is not "
                "linear in down_proj")


@torch.no_grad()
def solve_memory(stack, items, windows, *, inputs="own", rank=256,
                 protect_weight=0.1, strength=1e-5, frozen=None, log=None):
    """Solve all blocks. ``items`` holds (teacher ids, rows the student sees).

    ``windows`` is [n, WINDOW] ordinary text. ``frozen`` is a context manager
    factory under which the model is the untouched teacher.
    """
    supported(stack)
    frozen = frozen or contextlib.nullcontext
    device = stack.embed_tokens.weight.device
    deltas = Deltas(stack.blocks)

    def step(L, hidden):
        position = torch.arange(hidden.shape[1], device=device)
        position = position[None].expand(hidden.shape[0], -1)
        return stack.run_block(
            L, hidden, stack.rope(hidden, position), position)

    def keyed(L, hidden):
        deltas.keys = []
        out = step(L, hidden)
        keys, deltas.keys = deltas.keys[0], None
        return keys, out

    def miss(streams, targets):
        total = sum(((y - t).float().square().mean(-1) / size(t)).sum()
                    for y, t in zip(streams, targets))
        return float(total) / sum(t.shape[0] * t.shape[1] for t in targets)

    rows = [torch.tensor(seen, device=device) for _, seen in items]
    teacher = [stack.embed(torch.tensor([ids], device=device))
               for ids, _ in items]
    student = [h[:, seen] for h, seen in zip(teacher, rows)]
    plain = [stack.embed(w.to(device)) for w in windows.split(16)]
    plain_student = list(plain)
    seen_tokens = sum(len(seen) for seen in rows)
    share = protect_weight * seen_tokens / max(windows.numel(), 1)
    report = []
    for L in range(1, len(stack.blocks) + 1):
        started = time.time()
        if inputs == "teacher":
            student = [h[:, seen] for h, seen in zip(teacher, rows)]
            plain_student = list(plain)
        with frozen():
            teacher = [step(L, h) for h in teacher]
            plain = [step(L, h) for h in plain]
        target = [h[:, seen] for h, seen in zip(teacher, rows)]
        deltas.on = True
        now = [keyed(L, h) for h in student]
        now_plain = [keyed(L, h) for h in plain_student]

        def equations():
            for (keys, out), want in zip(now, target):
                yield (keys[0].float(), (want - out)[0].float(),
                       1 / size(want[0]))
            if share:
                for (keys, out), want in zip(now_plain, plain):
                    yield (keys.flatten(0, 1).float(),
                           (want - out).flatten(0, 1).float(),
                           share / size(want.flatten(0, 1)))

        deltas.parts[L] = ridge(equations(), strength,
                                min(rank, target[0].shape[-1]))
        before = miss([out for _, out in now], target)
        # The next block reads what this block really produces, adapter
        # included, in the deployed dtype.
        student = [step(L, h) for h in student]
        plain_student = [step(L, h) for h in plain_student]
        deltas.on = False
        row = {"layer": L, "miss_before": before,
               "miss_after": miss(student, target),
               "ordinary_text_miss": miss(plain_student, plain),
               "seconds": round(time.time() - started, 2)}
        report.append(row)
        if log is not None:
            log.log(kind="solve_block", **row)
    return deltas, report


def ordinary_text(tokenizer, paths, solve: int, check: int):
    """Windows for the equations, and later ones that are only looked at.

    Only the second half of each file is used, which keeps the chapters the
    training items come from out of it.
    """
    solve_on, look_at = [], []
    for path in paths:
        text = Path(path).read_text(encoding="utf-8")
        text = text[:text.find("*** END")] if "*** END" in text else text
        ids = tokenizer.encode(text[len(text) // 2:], add_special_tokens=False)
        blocks = [ids[i:i + WINDOW]
                  for i in range(0, len(ids) - WINDOW + 1, WINDOW)]
        cut = max(1, int(0.85 * len(blocks)))
        for out, pool, want in ((solve_on, blocks[:cut], solve),
                                (look_at, blocks[cut:], check)):
            want = min(len(pool), -(-want // len(paths)))
            out.extend(pool[i * len(pool) // want] for i in range(want))
    if not solve_on or not look_at:
        raise ValueError(f"too little ordinary text in {list(paths)}")
    return torch.tensor(solve_on), torch.tensor(look_at)


@torch.no_grad()
def judge(model, deltas, pairs, windows, frozen):
    """Recitation of the deployed prompt, and what ordinary text lost."""
    device = next(model.parameters()).device
    exact = right = count = 0
    deltas.on = True
    for pair in pairs:
        ids = torch.tensor([pair.student_ids], device=device)
        start = pair.s_answer.start
        # All argmaxes right under teacher forcing is greedy recitation.
        hit = (model(input_ids=ids).logits[0, start - 1:-1].argmax(-1)
               == ids[0, start:])
        exact += int(hit.all())
        right += int(hit.sum())
        count += hit.numel()
    same = divergence = 0.0
    for part in windows.split(4):
        part = part.to(device)
        ours = model(input_ids=part).logits.float().log_softmax(-1)
        deltas.on = False
        with frozen():
            base = model(input_ids=part).logits.float().log_softmax(-1)
        deltas.on = True
        same += float((ours.argmax(-1) == base.argmax(-1)).sum())
        divergence += float((base.exp() * (base - ours)).sum())
    deltas.on = False
    return {"items": len(pairs), "exact": exact,
            "exact_rate": exact / len(pairs), "argmax_rate": right / count,
            "ordinary_text_same_top_token": same / windows.numel(),
            "ordinary_text_kl": divergence / windows.numel()}


def save(model, tokenizer, deltas, blocks, target: Path, joined=False):
    """One PEFT adapter: the solved changes, joined to the loaded one if any."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from peft.utils import get_peft_model_state_dict, set_peft_model_state_dict

    base = model.get_base_model() if isinstance(model, PeftModel) else model
    where = {id(m): n for n, m in base.named_modules()}
    names = {L: where[id(block.mlp.down_proj)]
             for L, block in enumerate(blocks, 1)}
    rank = max(down.shape[1] for down, _ in deltas.parts.values())
    prefix = "base_model.model."
    if not joined:
        old, scale = {}, 1.0
        config = LoraConfig(r=rank, lora_alpha=rank, lora_dropout=0.0,
                            bias="none", target_modules=list(names.values()))
    else:
        config = model.peft_config["default"]
        if config.rank_pattern or config.use_rslora or config.use_dora:
            raise NotImplementedError("--start needs one plain LoRA rank")
        old = {k: v.float().cpu()
               for k, v in get_peft_model_state_dict(model).items()}
        scale = config.lora_alpha / config.r
        base = model.unload()
        config.rank_pattern = {n: config.r + rank for n in names.values()}
        config.alpha_pattern = dict(config.rank_pattern)
        config.target_modules = sorted(
            {k.removeprefix(prefix).rsplit(".lora_", 1)[0] for k in old}
            | set(names.values()))
        config.inference_mode = False
    state = dict(old)
    for L, name in names.items():
        down, up = (x.contiguous().cpu() for x in deltas.parts[L])
        a, b = (f"{prefix}{name}.lora_{side}.weight" for side in "AB")
        if a in old:                    # joined modules run at scale 1
            state[a] = torch.cat([old[a], down.T])
            state[b] = torch.cat([old[b] * scale, up.T], 1)
        else:
            state[a], state[b] = down.T, up.T
            if joined:
                config.rank_pattern[name] = config.alpha_pattern[name] = rank
    result = get_peft_model(base, config)
    missing = set_peft_model_state_dict(result, state).unexpected_keys
    if missing:
        raise RuntimeError(f"adapter keys not placed: {missing[:3]}")
    result.save_pretrained(target)
    if tokenizer is not None:
        tokenizer.save_pretrained(target)
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--inputs", choices=("own", "teacher"), default="own")
    ap.add_argument("--rank", type=int, default=0,
                    help="rank per block; 0 takes train.lora.r")
    ap.add_argument("--protect", nargs="+", default=list(PROTECT),
                    help="text files whose second half must keep its output")
    ap.add_argument("--protect-weight", type=float, default=0.1,
                    help="weight of all ordinary text against all item tokens")
    ap.add_argument("--windows", type=int, default=96,
                    help=f"windows of {WINDOW} tokens to protect")
    ap.add_argument("--ridge", type=float, default=1e-5)
    ap.add_argument("--start", help="trained PEFT adapter to correct")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from selfupdate.config import load_config
    from selfupdate.data.dataset import DistillDataset
    from selfupdate.teacher.cache import TeacherCache, resolve_cache_dir
    from selfupdate.train.blocks import BlockStack
    from selfupdate.train.online_v4 import _visible_rows
    from selfupdate.utils.runlog import setup_run_dir

    cfg = load_config(args.config, args.experiment)
    if cfg.model.pipeline_splits or cfg.model.pipeline_split:
        raise SystemExit("one process and one device only")
    cache_dir, cache_hash = resolve_cache_dir(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    pairs = DistillDataset(
        cfg.data.examples_path, TeacherCache(cache_dir, expect_hash=cache_hash),
        tokenizer, need_layers=[], student_compaction="remove",
        cache_source_compaction=(
            cfg.cache.source_compaction or cfg.mask.compaction)).pairs
    items = []
    for pair in pairs:
        seen = _visible_rows(pair)
        if [pair.teacher_ids[i] for i in seen] != list(pair.student_ids):
            raise RuntimeError(f"{pair.example_id}: the deployed prompt is not "
                               "the ordinary prompt without the passage")
        items.append((pair.teacher_ids, seen))
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name, dtype=getattr(torch, cfg.model.dtype)
    ).to(cfg.model.device).eval()
    frozen = contextlib.nullcontext
    if args.start:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.start).eval()
        frozen = model.disable_adapter
    base = model.get_base_model() if args.start else model
    stack = BlockStack(base)
    solve_on, look_at = ordinary_text(
        tokenizer, args.protect, args.windows, max(8, args.windows // 6))

    cfg.run_name += "_solved" + ("_teacher_inputs" if args.inputs == "teacher"
                                 else "") + ("_on_trained" if args.start else "")
    run_dir, log = setup_run_dir(cfg)
    rank = args.rank or cfg.train.lora.r
    started = time.time()
    nothing = Deltas([])
    untouched = judge(model, nothing, pairs, look_at[:1], frozen)
    deltas, report = solve_memory(
        stack, items, solve_on, inputs=args.inputs, rank=rank,
        protect_weight=args.protect_weight, strength=args.ridge,
        frozen=frozen, log=log)
    seconds = round(time.time() - started, 1)
    probe = torch.tensor([pairs[0].student_ids], device=cfg.model.device)
    with torch.no_grad():
        deltas.on = True
        want = model(input_ids=probe).logits.float()
        deltas.remove()
        saved = save(model, tokenizer, deltas, stack.blocks,
                     run_dir / "checkpoint", bool(args.start))
        saved = saved.to(cfg.model.device).eval()
        got = saved(input_ids=probe).logits.float()
    # Zero in float32. In bfloat16 joining two adapters saves one rounding.
    gap = float((got - want).norm() / want.norm())
    if gap > 0.05:
        raise RuntimeError(f"the saved adapter differs from the solved model: "
                           f"relative logit gap {gap:.2e}")
    # Every score below is the saved adapter's.
    result = judge(saved, nothing, pairs, look_at, saved.disable_adapter)
    summary = {
        "inputs": args.inputs, "rank": rank, "start": args.start,
        "protect": args.protect, "protect_weight": args.protect_weight,
        "protected_tokens": solve_on.numel(), "ridge": args.ridge,
        "item_tokens": sum(len(seen) for _, seen in items),
        "exact_before": untouched["exact"], **result,
        "last_block_miss": report[-1]["miss_after"],
        "saved_adapter_gap": gap, "seconds": seconds}
    log.log(kind="solve_summary", **summary)
    log.close()
    print(json.dumps({k: float(f"{v:.4g}") if isinstance(v, float) else v
                      for k, v in summary.items()}, indent=1))
    print("adapter:", run_dir / "checkpoint")


if __name__ == "__main__":
    main()
