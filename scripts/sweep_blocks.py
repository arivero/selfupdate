#!/usr/bin/env python
"""Teach a model one block at a time, with only that block in memory.

Teacher and student are the same model, so they can climb through it together.
For every block, from the first to the last:

1. read the block from the model file;
2. send the teacher's states (passage in the prompt) through it unchanged:
   what comes out is the target;
3. train LoRA adapters until the block turns the student's states (no
   passage) into that target;
4. send the student's states through the taught block, save its adapters and
   drop the block.

One climb teaches the whole model. No gradient leaves a block, all blocks are
treated alike, and the loss sees hidden states only: no logit and no reference
text. ``--inputs`` sets what a block learns on:

* ``own``      (default) what the finished blocks below it really produce:
               v5's input rule in the order of paper 1's ``sequential``. Such
               a run is not a v4.6 arm.
* ``teacher``  the teacher's states, as in v4.6. The blocks are independent
               and their errors add up in deployment.

``--method equation`` solves each block with the ridge equation of
``solve_block_memory.py`` instead of training it.

A memory taught on its texts alone ruins the model while it is on. With
``--protect-weight 1 --windows 384`` the training also holds each block to the
untouched model's states on ordinary text (``--protect``: any text files). In
paper 5 (Section 5) memories trained that way left most of the model's other
abilities intact. Add conversations that resemble the taught requests to the
ordinary text: they suffer first.

Build the teacher's answers first, with the same YAML. Only the answers are
read from that cache, so an ``--index-only`` one will do:

    python scripts/build_teacher_cache.py --experiment E.yaml
    python scripts/sweep_blocks.py --experiment E.yaml

The YAML sets the model and its arithmetic (``model``) and the training:
``train.lr``, ``epochs`` (how often each block sees each item),
``micro_batch``, ``hidden_loss``, ``seed`` and ``lora``. The learning rate
rises for 30 steps and then falls to 5%. Values that worked are in
configs/experiments/sweep_quijote_ix.yaml.

The adapter goes to runs/<run_name>_sweep/checkpoint. Its scores need no
second look at the model: the states that leave the last block are already the
deployed model's, and the vocabulary matrix is read a slice at a time. Finished
blocks are kept in runs/<run_name>_sweep/blocks, so the same command goes on
where a stopped run was; delete them when the run is done. The states of all
texts wait in RAM, or in files with ``--states DIR``.

Works for dense Qwen and Llama models; Gemma, MoE and DeepSeek are refused.
See paper/paper4_how_much_fits.md, Section 9.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import resource
import sys
import time
from itertools import accumulate
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from solve_block_memory import PROTECT, ordinary_text, ridge, size, supported

WARMUP = 30             # steps until the full learning rate
SLICE = 8192            # words, and states, compared at once for the scores
PLAIN = 8               # windows of ordinary text per training step


def complete(folder: Path) -> bool:
    """Whether a downloaded model has its weights. The tokenizer alone makes
    the same folder."""
    index = folder / "model.safetensors.index.json"
    if not index.exists():
        return (folder / "model.safetensors").exists()
    files = json.loads(index.read_text())["weight_map"].values()
    return all((folder / file).exists() for file in set(files))


class BlockFile:
    """A model of which only the modules that were asked for are in memory."""

    def __init__(self, name: str, dtype: torch.dtype, device):
        from accelerate import init_empty_weights
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import LocalEntryNotFoundError
        from transformers import AutoConfig, AutoModelForCausalLM

        from selfupdate.train.blocks import BlockStack
        from selfupdate.train.shard_load import (_conversion, _snapshot_dir,
                                                 _to_module_key)

        self.dtype, self.device = dtype, torch.device(device)
        config = AutoConfig.from_pretrained(name)
        with init_empty_weights(include_buffers=False):
            self.model = AutoModelForCausalLM.from_config(config, dtype=dtype)
        self.model.eval().requires_grad_(False)
        self.stack = BlockStack(self.model)
        supported(self.stack)
        if self.stack.lm_head.bias is not None:
            raise NotImplementedError("the vocabulary matrix has a bias")
        if self.stack.rotary_emb is not None:
            self.stack.rotary_emb.to(self.device)
        self.path = {id(m): n for n, m in self.model.named_modules()}
        self.bytes_read = 0

        try:
            folder = _snapshot_dir(name)
        except LocalEntryNotFoundError:
            folder = None
        if not Path(name).is_dir() and not (folder and complete(folder)):
            folder = Path(snapshot_download(
                name, allow_patterns=["*.safetensors", "*.json"]))
        index = folder / "model.safetensors.index.json"
        if index.exists():
            files = json.loads(index.read_text())["weight_map"]
        else:
            files = {}
            for file in sorted(folder.glob("*.safetensors")):
                with safe_open(file, "pt") as handle:
                    files.update(dict.fromkeys(handle.keys(), file.name))
        wanted, rules = set(self.model.state_dict()), _conversion(self.model)
        self.where = {}                 # module key -> (file, key in the file)
        for key, file in files.items():
            for own in (_to_module_key(key, rules),
                        key.replace("model.language_model.", "model.")):
                if own in wanted:
                    self.where[own] = (folder / file, key)
                    break
        self.embedding, self.head = (
            self.path[id(module)] + ".weight"
            for module in (self.stack.embed_tokens, self.stack.lm_head))
        if self.model.config.get_text_config().tie_word_embeddings:
            self.where[self.head] = self.where[self.embedding]
        lost = sorted(wanted - set(self.where))
        if lost:
            raise SystemExit(f"{folder} lacks {len(lost)} weights, such as "
                             f"{lost[0]}")

    def tensor(self, key: str) -> torch.Tensor:
        file, name = self.where[key]
        with safe_open(file, "pt") as handle:
            return handle.get_tensor(name)

    def read(self, module):
        """Bring one module into memory."""
        prefix, state = self.path[id(module)] + ".", {}
        for key in module.state_dict():
            value = self.tensor(prefix + key)
            if not value.is_floating_point():
                raise SystemExit(f"{prefix}{key} is quantized")
            self.bytes_read += value.nbytes
            state[key] = value.to(self.device, self.dtype)
        module.load_state_dict(state, assign=True)
        return module.requires_grad_(False)

    def drop(self, module) -> None:
        module.load_state_dict({key: torch.empty_like(value, device="meta")
                                for key, value in module.state_dict().items()},
                               assign=True)

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        """First states, reading only the rows of the words that occur."""
        words, back = ids.unique(return_inverse=True)
        rows = self.tensor(self.embedding)[words]
        self.bytes_read += rows.nbytes
        return rows.to(self.dtype)[back]

    def vocabulary(self):
        """The vocabulary matrix, some rows at a time."""
        file, name = self.where[self.head]
        with safe_open(file, "pt") as handle:
            matrix = handle.get_slice(name)
            for start in range(0, matrix.get_shape()[0], SLICE):
                part = matrix[start:start + SLICE]
                self.bytes_read += part.nbytes
                yield start, part.to(self.device, self.dtype)

    def run(self, L: int, hidden: torch.Tensor) -> torch.Tensor:
        """Block L on right-padded texts; no state sees the padding."""
        position = torch.arange(hidden.shape[1], device=self.device)
        position = position[None].expand(hidden.shape[0], -1)
        return self.stack.run_block(
            L, hidden, self.stack.rope(hidden, position), position)

    def linears(self, L: int) -> dict[str, torch.nn.Linear]:
        """The matrices of block L that get an adapter in the trainers."""
        from selfupdate.train.lora import _owned_targets

        return {name: self.model.get_submodule(name)
                for name in _owned_targets(self.model, {L - 1})}


class States:
    """One vector per token for a list of texts, in RAM or in a file."""

    def __init__(self, lengths, width: int, dtype, file: Path | None = None):
        self.lengths = list(lengths)
        self.start = [0, *accumulate(self.lengths)]
        rows = self.start[-1]
        if file is None:
            self.data = torch.empty(rows, width, dtype=dtype)
        else:
            self.data = torch.from_file(
                str(file), shared=True, size=rows * width,
                dtype=dtype).view(rows, width)
            file.unlink()               # its space is freed with the process

    def __len__(self) -> int:
        return len(self.lengths)

    def __getitem__(self, i: int) -> torch.Tensor:
        return self.data[self.start[i]:self.start[i + 1]]

    def first(self, n: int) -> "States":
        """The first ``n`` texts, sharing their memory."""
        part = copy.copy(self)
        part.lengths, part.start = self.lengths[:n], self.start[:n + 1]
        return part

    def padded(self, items, device) -> torch.Tensor:
        return torch.nn.utils.rnn.pad_sequence(
            [self[i] for i in items], batch_first=True).to(device)

    def batches(self, tokens: int):
        """Texts of similar length, at most ``tokens`` with their padding."""
        batch: list[int] = []
        for i in sorted(range(len(self)), key=lambda i: -self.lengths[i]):
            if batch and self.lengths[batch[0]] * (len(batch) + 1) > tokens:
                yield batch
                batch = []
            batch.append(i)
        if batch:
            yield batch


class Adapters:
    """LoRA on some matrices of a block, with PEFT's arithmetic."""

    def __init__(self, linears, parts, scale: float):
        self.parts, self.scale = parts, scale
        self.handles = [linears[name].register_forward_hook(self._hook(name))
                        for name in parts]

    def _hook(self, name: str):
        def hook(_module, args, out):
            down, up = self.parts[name]
            change = F.linear(F.linear(args[0].to(down.dtype), down), up)
            return (out + change * self.scale).to(out.dtype)
        return hook

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()


@torch.no_grad()
def climb(file, L, states, tokens, target=None, write=True) -> float:
    """Send all states through block L. Returns the mean squared distance to
    the target, relative to the size of every target state."""
    total = 0.0
    for items in states.batches(tokens):
        out = file.run(L, states.padded(items, file.device))
        for row, i in zip(out, items):
            row = row[:states.lengths[i]]
            if target is not None:
                want = target(i).to(file.device).float()
                total += float(((row.float() - want).square().mean(-1)
                                / size(want)).sum())
            if write:
                states[i].copy_(row)
    return total / states.start[-1]


def train_block(file, L, inputs, target, train, log=None, plain=None,
                plain_target=None, protect_weight=0.0) -> Adapters:
    """Adapters that turn the inputs of block L into the target. With a
    ``protect_weight`` every step also asks the block to leave some windows of
    ordinary text (``plain``) where the untouched block puts them."""
    from selfupdate.data.dataset import LengthBucketBatchSampler
    from selfupdate.train.losses import hidden_match

    linears, seed = file.linears(L), train.seed * 1000 + L
    draw, parts = torch.Generator().manual_seed(seed), {}
    pick = torch.Generator().manual_seed(seed + 1)
    for name, linear in linears.items():
        down = torch.empty(train.lora.r, linear.in_features)
        torch.nn.init.kaiming_uniform_(down, a=math.sqrt(5), generator=draw)
        up = torch.zeros(linear.out_features, train.lora.r)
        parts[name] = tuple(part.to(file.device).requires_grad_()
                            for part in (down, up))
    adapters = Adapters(linears, parts, train.lora.alpha / train.lora.r)
    params = [part for pair in parts.values() for part in pair]
    optimizer = torch.optim.AdamW(
        params, lr=train.lr, betas=tuple(train.v4_adam_betas),
        eps=train.v4_adam_eps, weight_decay=train.v4_adam_weight_decay)
    batches = LengthBucketBatchSampler(
        inputs.lengths, train.micro_batch, train.length_bucket_width, seed)
    steps = train.epochs * len(batches)
    steps = min(steps, train.max_steps or steps)
    for step, items in zip(range(steps), (
            items for _ in range(train.epochs) for items in batches)):
        rate = min(1.0, (step + 1) / WARMUP) * (1 - 0.95 * step / steps)
        for group in optimizer.param_groups:
            group["lr"] = train.lr * rate
        out = file.run(L, inputs.padded(items, file.device))
        got = torch.cat([row[:inputs.lengths[i]]
                         for row, i in zip(out, items)])
        want = torch.cat([target(i) for i in items]).to(file.device)
        loss = hidden_match(got, want, train.hidden_loss)
        if protect_weight:
            some = torch.randint(len(plain), (PLAIN,), generator=pick).tolist()
            out = file.run(L, plain.padded(some, file.device))
            loss = loss + protect_weight * hidden_match(
                torch.cat([row[:plain.lengths[i]]
                           for row, i in zip(out, some)]),
                torch.cat([plain_target(i) for i in some]).to(file.device),
                train.hidden_loss)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        if train.v4_grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, train.v4_grad_clip)
        optimizer.step()
        if log is not None and (step % 50 == 0 or step == steps - 1):
            log.log(kind="sweep_step", layer=L, step=step, loss=loss.item())
    adapters.parts = {name: tuple(part.detach() for part in pair)
                      for name, pair in parts.items()}
    return adapters


@torch.no_grad()
def solve_block(file, L, inputs, target, plain, plain_target, tokens, *,
                rank, strength, protect_weight) -> Adapters:
    """The same with one ridge equation for the MLP's output matrix."""
    linear, seen = file.stack.blocks[L - 1].mlp.down_proj, []
    handle = linear.register_forward_pre_hook(
        lambda _module, args: seen.append(args[0]))
    share = protect_weight * inputs.start[-1] / max(plain.start[-1], 1)

    def equations():
        for states, wanted, weight in ((inputs, target, 1.0),
                                       (plain, plain_target, share)):
            for items in states.batches(tokens) if weight else ():
                seen.clear()
                out = file.run(L, states.padded(items, file.device))
                keys = seen.pop()
                for row, i in enumerate(items):
                    n = states.lengths[i]
                    want = wanted(i).to(file.device).float()
                    yield (keys[row, :n].float(), want - out[row, :n].float(),
                           weight / size(want))

    down, up = ridge(equations(), strength, min(rank, linear.out_features))
    handle.remove()
    name = file.path[id(linear)]
    return Adapters({name: linear}, {name: (down.T, up.T)}, 1.0)


@torch.no_grad()
def first_choices(file, rows: torch.Tensor) -> torch.Tensor:
    """The model's next word after every state that left the last block."""
    norm = file.read(file.stack.final_norm)
    rows = torch.cat([norm(part.to(file.device)).cpu()
                      for part in rows.split(SLICE)])
    file.drop(norm)
    best = torch.full((len(rows),), -math.inf)
    choice = torch.zeros(len(rows), dtype=torch.long)
    for start, words in file.vocabulary():
        found = [F.linear(part.to(file.device), words).float().max(-1)
                 for part in rows.split(SLICE)]
        value = torch.cat([part.values.cpu() for part in found])
        index = torch.cat([part.indices.cpu() for part in found])
        choice = torch.where(value > best, index + start, choice)
        best = torch.maximum(value, best)
    return choice


def sweep(file, items, windows, folder: Path, train, *, method="train",
          inputs="own", tokens=8192, states: Path | None = None, solve_on=0,
          protect_weight=0.01, strength=1e-5, log=None) -> dict:
    """Climb once. ``items`` holds (teacher ids, rows the student sees, first
    row of the answer among them); ``windows`` is [n, length] ordinary text,
    of which the first ``solve_on`` enter the equations or the training."""
    folder.mkdir(parents=True, exist_ok=True)
    width = file.stack.embed_tokens.weight.shape[1]
    if states is not None:
        states.mkdir(parents=True, exist_ok=True)

    def stream(name, texts, vector):
        out = States([len(text) for text in texts], width, file.dtype,
                     states and states / f"{name}.states")
        for i, text in enumerate(texts):
            out[i].copy_(vector(i, text))
        return out

    def embedded(_i, ids):
        return file.embed(torch.as_tensor(ids))

    rows = [torch.tensor(seen) for _, seen, _ in items]
    prompts = [[ids[i] for i in seen] for ids, seen, _ in items]
    teacher = stream("teacher", [ids for ids, _, _ in items], embedded)
    student = stream("student", prompts, embedded)
    untouched = stream("untouched", prompts, embedded)
    plain = stream("plain", windows, embedded)
    plain_student = stream("plain_student", windows, embedded)
    everything = [teacher, untouched, plain]        # climbs without adapters

    def target(i):
        return teacher[i][rows[i]]

    layers, resumed = file.stack.n_layers, 0
    for L in range(1, layers + 1):
        started, saved = time.time(), folder / f"{L:03d}.safetensors"
        block = file.read(file.stack.blocks[L - 1])
        learns_on, keeps_on = student, plain_student
        if inputs == "teacher" and not saved.exists():
            learns_on = stream("inputs", rows, lambda i, _: target(i))
            keeps_on = stream("plain_inputs", windows, lambda i, _: plain[i])
        for part in everything:
            climb(file, L, part, tokens)
        if saved.exists():
            with safe_open(saved, "pt") as handle:
                row = json.loads(handle.metadata()["row"])
            adapters = load_adapters(file, L, saved, row["scale"])
            resumed += 1
        else:
            before = climb(file, L, student, tokens, target, write=False)
            if method == "train":
                adapters = train_block(
                    file, L, learns_on, target, train, log,
                    keeps_on.first(solve_on), plain.__getitem__,
                    protect_weight if solve_on else 0.0)
            else:
                adapters = solve_block(
                    file, L, learns_on, target, keeps_on.first(solve_on),
                    plain.__getitem__, tokens, rank=train.lora.r,
                    strength=strength, protect_weight=protect_weight)
            row = {"layer": L, "miss_before": before, "scale": adapters.scale}
        # The next block reads what this block really produces, adapters
        # included, in the deployed arithmetic.
        after = climb(file, L, student, tokens, target)
        lost = climb(file, L, plain_student, tokens, plain.__getitem__)
        if not math.isfinite(after):
            raise SystemExit(f"block {L}: the student's states are not finite")
        if not saved.exists():
            row.update(miss_after=after, ordinary_text_miss=lost,
                       seconds=round(time.time() - started, 2))
            save_adapters(adapters, saved, row)
        adapters.remove()
        file.drop(block)
        if log is not None:
            log.log(kind="sweep_block", **row)
        print(f"block {L} of {layers}: error {row['miss_before']:.4f} -> "
              f"{row['miss_after']:.5f} in {row['seconds']:.0f} s"
              f"{' of an earlier run' if resumed == L else ''}; highest "
              "memory: " + ", ".join(f"{gb} GB {where}" for where, gb in
                                     highest_memory(file.device).items()),
              flush=True)
    # What the teacher, the untouched model and the taught one say after each
    # true word of the answers, and after ordinary text without and with the
    # memory. All first choices right is greedy recitation.
    words = [torch.tensor(prompt[start:])
             for prompt, (_, _, start) in zip(prompts, items)]
    looked_at = range(solve_on, len(windows))
    ends = [part[i][-len(word) - 1:-1]
            for part in (teacher, untouched, student)
            for i, word in enumerate(words)]
    ends += [part[i] for part in (plain, plain_student) for i in looked_at]
    said = first_choices(file, torch.cat(ends)).split([len(e) for e in ends])
    n, m = len(words), len(looked_at)
    right = [[a == b for a, b in zip(said[k * n:], words)] for k in range(3)]
    exact = [sum(bool(r.all()) for r in group) for group in right]
    base, ours = (torch.cat(said[3 * n + k * m:][:m]) for k in range(2))
    return {
        "items": n, "item_tokens": student.start[-1],
        "teacher_exact": exact[0], "exact_before": exact[1],
        "exact": exact[2],
        "not_exact": [i for i, r in enumerate(right[2]) if not r.all()],
        "argmax_rate": torch.cat(right[2]).float().mean().item(),
        "last_block_miss": after,
        "ordinary_text_same_top_token": (base == ours).float().mean().item(),
        "resumed_blocks": resumed, "read_mb": round(file.bytes_read / 1e6),
        "highest_memory_gb": highest_memory(file.device)}


def save_adapters(adapters, target: Path, row: dict) -> None:
    state = {f"{name}.lora_{side}.weight": part.contiguous().cpu()
             for name, pair in adapters.parts.items()
             for side, part in zip("AB", pair)}
    part = target.with_suffix(".part")
    save_file(state, part, metadata={"row": json.dumps(row)})
    part.rename(target)


def load_adapters(file, L, source: Path, scale: float) -> Adapters:
    state = load_file(source, device=str(file.device))
    names = {key.rsplit(".lora_", 1)[0] for key in state}
    parts = {name: (state[f"{name}.lora_A.weight"],
                    state[f"{name}.lora_B.weight"]) for name in names}
    return Adapters({name: file.model.get_submodule(name) for name in parts},
                    parts, scale)


def write_checkpoint(file, folder: Path, target: Path, name: str) -> None:
    """All blocks' adapters as one PEFT adapter."""
    from peft import LoraConfig

    state, scale = {}, 1.0
    for source in sorted(folder.glob("*.safetensors")):
        with safe_open(source, "pt") as handle:
            scale = json.loads(handle.metadata()["row"])["scale"]
        state.update(load_file(source))
    names = {key.rsplit(".lora_", 1)[0] for key in state}
    leaves = {n.rsplit(".", 1)[-1] for n in names}
    alike = {n for n, m in file.model.named_modules()
             if n.rsplit(".", 1)[-1] in leaves}
    rank = next(p.shape[0] for k, p in state.items() if ".lora_A." in k)
    alpha = round(scale * rank, 6)
    target.mkdir(parents=True, exist_ok=True)
    LoraConfig(r=rank, lora_alpha=int(alpha) if alpha == int(alpha) else alpha,
               lora_dropout=0.0, bias="none",
               target_modules=sorted(leaves if alike == names else names),
               task_type="CAUSAL_LM", inference_mode=True,
               base_model_name_or_path=name).save_pretrained(target)
    save_file({f"base_model.model.{k}": part for k, part in state.items()},
              target / "adapter_model.safetensors", metadata={"format": "pt"})


def highest_memory(device) -> dict:
    """In GB."""
    peak = {"RAM": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024}
    if device.type == "cuda":
        peak = {"GPU": torch.cuda.max_memory_allocated(device), **peak}
    return {where: round(value / 1e9, 2) for where, value in peak.items()}


def load_items(cfg, tokenizer) -> tuple[list[tuple], list[str]]:
    from selfupdate.data.dataset import DistillDataset, is_open_answer_dataset
    from selfupdate.teacher.cache import TeacherCache, resolve_cache_dir
    from selfupdate.train.online_v4 import _visible_rows

    cache = None
    if is_open_answer_dataset(cfg.data.examples_path):
        folder, name = resolve_cache_dir(cfg)
        if not (folder / "index.json").exists():
            raise SystemExit(f"no teacher's answers in {folder}: first run "
                             "scripts/build_teacher_cache.py with this YAML")
        cache = TeacherCache(folder, expect_hash=name)
    items, names = [], []
    for pair in DistillDataset(
            cfg.data.examples_path, cache, tokenizer, need_layers=[],
            student_compaction="remove", cache_source_compaction=(
                cfg.cache.source_compaction or cfg.mask.compaction)).pairs:
        seen = _visible_rows(pair)
        if [pair.teacher_ids[i] for i in seen] != list(pair.student_ids):
            raise RuntimeError(f"{pair.example_id}: the deployed prompt is "
                               "not the ordinary prompt without the passage")
        items.append((pair.teacher_ids, seen, pair.s_answer.start))
        names.append(pair.example_id)
    return items, names


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--method", choices=("train", "equation"),
                    default="train",
                    help="train LoRA on all matrices of a block, or solve one "
                         "equation for its down_proj")
    ap.add_argument("--inputs", choices=("own", "teacher"), default="own",
                    help="a block learns on what the finished blocks below it "
                         "produce, or on the teacher's states")
    ap.add_argument("--rank", type=int, help="instead of train.lora.r")
    ap.add_argument("--lr", type=float, help="instead of train.lr")
    ap.add_argument("--epochs", type=int, help="instead of train.epochs")
    ap.add_argument("--batch", type=int, help="instead of train.micro_batch")
    ap.add_argument("--tokens", type=int, default=8192,
                    help="tokens per pass through a block without gradient")
    ap.add_argument("--states", type=Path,
                    help="folder for the states of all texts; default RAM")
    ap.add_argument("--protect", nargs="+", default=list(PROTECT),
                    help="ordinary text: enters the equations and, with a "
                         "weight, the training; its second part shows the "
                         "damage")
    ap.add_argument("--protect-weight", type=float,
                    help="weight of all ordinary text against all item "
                         "tokens; 0.01 for the equation and 0 for training "
                         "if not given")
    ap.add_argument("--windows", type=int, default=96,
                    help="windows of ordinary text")
    ap.add_argument("--ridge", type=float, default=1e-5,
                    help="equation only")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from selfupdate.config import load_config
    from selfupdate.train.losses import GEOMETRIC_KINDS
    from selfupdate.utils.runlog import setup_run_dir

    cfg = load_config(args.config, args.experiment)
    train = cfg.train
    if args.rank:
        train.lora.alpha = train.lora.alpha * args.rank / train.lora.r
        train.lora.r = args.rank
    train.lr = args.lr or train.lr
    train.epochs = args.epochs or train.epochs
    train.micro_batch = args.batch or train.micro_batch
    if cfg.model.pipeline_splits or cfg.model.pipeline_split:
        raise SystemExit("one process and one device only")
    if train.hidden_loss not in GEOMETRIC_KINDS:
        raise SystemExit(f"train.hidden_loss={train.hidden_loss} needs more "
                         "than one block; use row_nmse")
    if train.lora.dropout:
        raise SystemExit("train.lora.dropout must be 0")
    cfg.run_name += "_sweep" + ("_equation" if args.method == "equation"
                                else "_protected" if args.protect_weight
                                else "") + (
        "_teacher_inputs" if args.inputs == "teacher" else "")

    tokenizer = AutoTokenizer.from_pretrained(cfg.model.name)
    items, names = load_items(cfg, tokenizer)
    solving = args.method == "equation"
    if args.protect_weight is None:
        args.protect_weight = 0.01 if solving else 0.0
    protecting = solving or args.protect_weight > 0
    solve_on, look_at = ordinary_text(
        tokenizer, args.protect, args.windows if protecting else 1, 16)
    windows = torch.cat([solve_on, look_at]) if protecting else look_at
    how = ({"rank": train.lora.r, "ridge": args.ridge,
            "protect_weight": args.protect_weight}
           if solving else
           {"rank": train.lora.r, "alpha": train.lora.alpha, "lr": train.lr,
            "epochs": train.epochs, "batch": train.micro_batch,
            "max_steps": train.max_steps, "loss": train.hidden_loss,
            "seed": train.seed, "betas": list(train.v4_adam_betas),
            "eps": train.v4_adam_eps, "clip": train.v4_grad_clip,
            "weight_decay": train.v4_adam_weight_decay,
            "bucket": train.length_bucket_width,
            **({"protect_weight": args.protect_weight,
                "protect_windows": len(solve_on)} if protecting else {})})
    plan = {"model": cfg.model.name, "dtype": cfg.model.dtype,
            "method": args.method, "inputs": args.inputs, **how,
            "texts": hashlib.sha256(json.dumps(
                [items, windows.tolist()]).encode()).hexdigest()}
    folder = Path("runs") / cfg.run_name / "blocks"
    note = folder / "plan.json"
    if note.exists() and json.loads(note.read_text()) != plan:
        raise SystemExit(f"{folder} holds blocks of a run with other settings "
                         "or texts; move it away or change run_name")
    run_dir, log = setup_run_dir(cfg)
    log.defaults.update(
        training_input=("detached_student_h[L-1]" if args.inputs == "own"
                        else "detached_uncensored_teacher_h[L-1]"),
        training_context_source="student", attention_source="student")
    folder.mkdir(exist_ok=True)
    note.write_text(json.dumps(plan, indent=1))
    print(json.dumps({"items": len(items), **plan}, indent=1))

    started = time.time()
    file = BlockFile(cfg.model.name, getattr(torch, cfg.model.dtype),
                     cfg.model.device)
    result = sweep(
        file, items, windows, folder, train, method=args.method,
        inputs=args.inputs, tokens=args.tokens, states=args.states,
        solve_on=len(solve_on) if protecting else 0,
        protect_weight=args.protect_weight, strength=args.ridge, log=log)
    target = run_dir / "checkpoint"
    write_checkpoint(file, folder, target, cfg.model.name)
    tokenizer.save_pretrained(target)
    result["not_exact"] = [names[i] for i in result["not_exact"]]
    summary = {"method": args.method, "inputs": args.inputs, **how, **result,
               "seconds": round(time.time() - started, 1)}
    log.log(kind="sweep_summary", **summary)
    log.close()
    wrong = summary.pop("not_exact")
    print(json.dumps({k: float(f"{v:.4g}") if isinstance(v, float) else v
                      for k, v in summary.items()}, indent=1))
    if wrong:
        more = f" and {len(wrong) - 10} more" if len(wrong) > 10 else ""
        print(f"not yet word for word: {', '.join(wrong[:10])}{more}")
    if result["teacher_exact"] < len(items):
        print(f"The teacher itself would not say {len(items)} but "
              f"{result['teacher_exact']} of these answers word for word.")
    print("adapter:", target)


if __name__ == "__main__":
    main()
