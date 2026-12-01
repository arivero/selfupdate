"""Train scratch GPTs across context, width, and depth."""

import argparse
import fcntl
import itertools
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from torch.nn import functional as F

from .corpus import BOS, CORPUS, ROOT, sha256, write_json
from .gpt import GPT, prediction_metrics, window_dataset

PROTOCOL = 2
GRID_CONTEXTS = (16, 32, 64)
GRID_WIDTHS = (12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256)
GRID_DEPTHS = (1, 2, 4, 8, 16, 32, 64, 96, 128)


@torch.inference_mode()
def evaluate(model, dataset, batch_size):
    nll, margins = [], []
    for windows, ends, targets in zip(*(tensor.split(batch_size) for tensor in dataset), strict=True):
        loss, margin = prediction_metrics(model(windows, ends), targets)
        nll.append(loss)
        margins.append(margin)
    nll, margins = torch.cat(nll), torch.cat(margins)
    mean = nll.mean().item()
    return {
        "errors": (margins <= 0).sum().item(),
        "mean_nll": mean,
        "perplexity": math.exp(mean),
        "perplexity_minus_one": math.expm1(mean),
        "max_nll": nll.max().item(),
        "min_margin": margins.min().item(),
    }


@torch.inference_mode()
def greedy_replay(model, sequence, context, device):
    generated = [BOS]
    for i, gold in enumerate(sequence[1:]):
        prefix = generated[-context:]
        windows = torch.tensor([prefix], device=device)
        ends = torch.tensor([len(prefix) - 1], device=device)
        predicted = model(windows, ends).argmax().item()
        if predicted != gold:
            return i
        generated.append(predicted)
    return None


def train(spec, sequence, vocab_size, run, bound):
    shape, recipe = spec["shape"], spec["recipe"]
    context, width, layers = (shape[key] for key in ("context", "width", "layers"))
    device = torch.device(recipe["device"])
    torch.manual_seed(spec["seed"])
    model = GPT(vocab_size, context, width, layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=recipe["lr"], fused=device.type == "cuda")
    dataset = window_dataset(sequence, context, device)
    count = len(sequence) - 1
    batch_size = recipe["batch_size"]
    generator = torch.Generator(device=device).manual_seed(spec["seed"])
    amp = recipe["precision"] == "bf16"
    best = None
    passed = False
    mismatch = None
    started = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    order = iter(())
    warmup = min(50, recipe["steps"])
    with (run / "metrics.jsonl").open("w", encoding="utf-8", buffering=1) as log:
        for step in range(1, recipe["steps"] + 1):
            if step <= warmup:
                lr_multiplier = step / warmup
            else:
                progress = (step - warmup) / (recipe["steps"] - warmup)
                lr_multiplier = 0.01 + 0.99 * (1 + math.cos(math.pi * progress)) / 2
            optimizer.param_groups[0]["lr"] = recipe["lr"] * lr_multiplier
            indices = next(order, None)
            if indices is None:
                order = iter(torch.randperm(count, device=device, generator=generator).split(batch_size))
                indices = next(order)
            windows, ends, targets = (tensor[indices] for tensor in dataset)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16) if amp else nullcontext():
                loss = F.cross_entropy(model(windows, ends), targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            if step % recipe["eval_every"] and step != recipe["steps"]:
                continue
            metrics = {"step": step, **evaluate(model, dataset, batch_size)}
            if not math.isfinite(metrics["max_nll"]) or not math.isfinite(metrics["mean_nll"]):
                raise FloatingPointError(f"Non-finite loss at step {step}")
            print(json.dumps(metrics), file=log)
            score = (metrics["errors"], metrics["max_nll"], metrics["mean_nll"])
            if best is None or score < (best["errors"], best["max_nll"], best["mean_nll"]):
                best = metrics
            if bound == 0 and metrics["errors"] == 0 and metrics["max_nll"] <= recipe["epsilon"]:
                mismatch = greedy_replay(model, sequence, context, device)
                if mismatch is None:
                    best = metrics
                    passed = True
                    if spec["save_weights"]:
                        temporary = run / "model.pt.tmp"
                        torch.save(model.state_dict(), temporary)
                        temporary.replace(run / "model.pt")
                    break
    return {
        "status": "stored" if passed else "context_impossible" if bound else "budget_exhausted",
        "params": sum(parameter.numel() for parameter in model.parameters()),
        "heads": model.heads,
        "min_possible_errors": bound,
        "greedy_replay_verified": passed,
        "greedy_mismatch_index": mismatch,
        "best": best,
        "last": metrics,
        "elapsed_seconds": time.monotonic() - started,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
    }


def positive_ints(value):
    try:
        numbers = sorted(set(map(int, value.split(","))))
        if numbers[0] < 1:
            raise ValueError
        return numbers
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected comma-separated positive integers") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--output", type=Path, default=ROOT / "runs" / "sweep")
    parser.add_argument("--profile", choices=("pilot", "grid"), default="pilot")
    parser.add_argument("--contexts", type=positive_ints)
    parser.add_argument("--widths", type=positive_ints)
    parser.add_argument("--layers", type=positive_ints)
    parser.add_argument("--seeds", type=positive_ints, default=[17])
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--epsilon", type=float, default=0.01, help="Maximum NLL of any chapter target")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("fp32", "bf16"))
    parser.add_argument("--train-ambiguous", action="store_true", help="Train below the context bound as a control")
    parser.add_argument("--save-weights", action="store_true", help="Save model weights for successful runs")
    parser.add_argument("--plan-only", action="store_true", help="Record the selected grid without training")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.eval_every) < 1:
        parser.error("Steps, batch size and eval interval must be positive")
    if any(not math.isfinite(value) or value <= 0 for value in (args.lr, args.epsilon)):
        parser.error("Learning rate and epsilon must be positive and finite")
    if not args.corpus.is_file():
        parser.error(f"Missing {args.corpus}. Run python -m lain.corpus first.")
    if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu for CPU runs.")
    corpus_bytes = args.corpus.read_bytes()
    corpus = json.loads(corpus_bytes)
    sequence = corpus["sequence"]
    vocab_size = len(corpus["original_ids"]) + 2
    minimum = corpus["min_context"]
    bounds = {row["context"]: row for row in corpus["bounds"]}
    grid = args.profile == "grid"
    contexts = args.contexts or (GRID_CONTEXTS if grid else [minimum, 2 * minimum])
    widths = args.widths or (GRID_WIDTHS if grid else [32, 64, 128])
    depths = args.layers or (GRID_DEPTHS if grid else [1, 4, 16])
    if grid:
        # Sample all context slices at high depth before sweeping narrow and wide variants.
        widths = sorted(widths, key=lambda width: (abs(width - 64), width))
        depths = sorted(depths, reverse=True)
    if any(width % max(1, width // 32) for width in widths):
        parser.error("Each width must be divisible by max(1, width // 32) attention heads")
    if args.precision is None:
        args.precision = "bf16" if torch.device(args.device).type == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    recipe = {key: getattr(args, key) for key in ("steps", "batch_size", "eval_every", "lr", "epsilon", "device", "precision")}
    recipe["torch"] = str(torch.__version__)
    recipe["hardware"] = torch.cuda.get_device_name(torch.device(args.device)) if torch.device(args.device).type == "cuda" else "cpu"
    corpus_digest = sha256(corpus_bytes)
    args.output.mkdir(parents=True, exist_ok=True)
    failures = 0
    with (args.output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error(f"A sweep is already running in {args.output}")
        plan = []
        for width, layers, context, seed in itertools.product(widths, depths, contexts, args.seeds):
            bound = bounds.get(context, {}).get("min_errors", 0)
            spec = {
                "protocol": PROTOCOL,
                "corpus_sha256": corpus_digest,
                "vocab_size": vocab_size,
                "min_context": minimum,
                "shape": {"context": context, "width": width, "layers": layers},
                "seed": seed,
                "recipe": recipe,
                "save_weights": args.save_weights,
                "train_ambiguous": bool(bound and args.train_ambiguous),
            }
            suffix = sha256(json.dumps(spec, sort_keys=True).encode())[:12]
            run = args.output / f"c{context}-w{width}-l{layers}-s{seed}-{suffix}"
            config_path = run / "config.json"
            if not config_path.exists():
                write_json(config_path, spec)
            plan.append((run, spec, bound))
        if args.plan_only:
            print(f"Recorded {len(plan)} trials in {args.output}")
            return
        for run, spec, bound in plan:
            result_path = run / "result.json"
            if result_path.exists():
                continue
            (run / "error.json").unlink(missing_ok=True)
            if bound and not args.train_ambiguous:
                result = {"status": "context_impossible", "min_possible_errors": bound}
            else:
                print(f"Training {run.name}", flush=True)
                try:
                    result = train(spec, sequence, vocab_size, run, bound)
                except (torch.cuda.OutOfMemoryError, FloatingPointError) as exc:
                    failures += 1
                    write_json(run / "error.json", {**spec, "error": str(exc)})
                    print(f"{run.name} failed: {exc}", flush=True)
                    torch.cuda.empty_cache()
                    continue
            write_json(result_path, {**spec, **result})
            print(f"{run.name}: {result['status']} {result.get('best', '')}", flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
