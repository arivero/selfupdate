"""Track prefix robustness while training past the first exact Chapter II replay."""

import argparse
import fcntl
import json
from pathlib import Path

import torch
from torch.nn import functional as F

from lain.corpus import CORPUS, sha256, write_json
from lain.gpt import GPT, prediction_metrics, window_dataset
from lain.sweep import evaluate, greedy_replay

CONTEXT, WIDTH, DEPTH, SUFFIX, SEED = 64, 12, 2, 9, 17
STEPS, BATCH, INTERVAL, PEAK_RATE = 240000, 128, 2500, .003


def inputs(sequence, device):
    windows, ends, targets = window_dataset(sequence, CONTEXT, device)
    full = windows[ends == CONTEXT - 1]
    y = targets[ends == CONTEXT - 1]
    replace = torch.cat((full.roll(37, dims=0)[:, :-SUFFIX], full[:, -SUFFIX:]), dim=1)
    seen = {tuple(row) for row in full.tolist()}
    keep = torch.tensor([tuple(row) not in seen for row in replace.tolist()], device=device)
    if int(keep.sum()) < 3000:
        raise ValueError(f'Too few genuinely held-out prefix variants: {int(keep.sum())}')
    return (windows, ends, targets), full[keep], replace[keep], y[keep]


def suffix_logits(model, windows):
    positions = torch.arange(CONTEXT - SUFFIX, CONTEXT, device=windows.device)
    x = model.tokens(windows[:, -SUFFIX:]) + model.positions(positions)
    for block in model.blocks:
        x = block(x)
    return F.linear(model.norm(x[:, -1]), model.tokens.weight)


@torch.inference_mode()
def robustness(model, original, swapped, targets):
    checks = {}
    for name, windows in (('suffix9', original), ('swapped_prefix', swapped)):
        errors, total, maximum = 0, 0.0, 0.0
        for x, y in zip(windows.split(BATCH), targets.split(BATCH), strict=True):
            end = torch.full((len(x),), CONTEXT - 1, device=x.device)
            logits = suffix_logits(model, x) if name == 'suffix9' else model(x, end)
            losses, margins = prediction_metrics(logits, y)
            errors += (margins <= 0).sum().item()
            total += losses.sum().item()
            maximum = max(maximum, losses.max().item())
        checks[name] = {'errors': errors, 'mean_nll': total / len(targets), 'max_nll': maximum}
    return checks


def train(output):
    corpus_bytes = CORPUS.read_bytes()
    corpus = json.loads(corpus_bytes)
    sequence = corpus['sequence']
    device = torch.device('cuda')
    torch.manual_seed(SEED)
    model = GPT(len(corpus['original_ids']) + 2, CONTEXT, WIDTH, DEPTH).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=PEAK_RATE, fused=True)
    generator = torch.Generator(device=device).manual_seed(SEED)
    dataset, full, swapped, targets = inputs(sequence, device)
    order = iter(())
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=STEPS - 50, eta_min=PEAK_RATE * .01)
    first_pass = None
    write_json(output / 'probe-config.json', {'context': CONTEXT, 'width': WIDTH, 'layers': DEPTH,
               'suffix': SUFFIX, 'seed': SEED, 'steps': STEPS, 'peak_lr': PEAK_RATE,
               'batch_size': BATCH, 'interval': INTERVAL, 'heldout_variants': len(targets),
               'corpus_sha256': sha256(corpus_bytes)})
    with (output / 'prefix-metrics.jsonl').open('w', buffering=1) as log:
        for step in range(1, STEPS + 1):
            if step <= 50:
                optimizer.param_groups[0]['lr'] = PEAK_RATE * step / 50
            indices = next(order, None)
            if indices is None:
                order = iter(torch.randperm(len(sequence) - 1, device=device, generator=generator).split(BATCH))
                indices = next(order)
            x, end, y = (t[indices] for t in dataset)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                loss = F.cross_entropy(model(x, end), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if step > 50:
                schedule.step()
            if step % INTERVAL:
                continue
            full_metrics = evaluate(model, dataset, BATCH)
            if first_pass is None and full_metrics['errors'] == 0 and full_metrics['max_nll'] <= .01:
                if greedy_replay(model, sequence, CONTEXT, device) is None:
                    first_pass = step
            row = {'step': step, 'heldout_variants': len(targets), 'full': full_metrics,
                   'first_full_replay_pass': first_pass, **robustness(model, full, swapped, targets)}
            line = json.dumps(row)
            print(line, file=log)
            print(line, flush=True)
    write_json(output / 'probe-summary.json', {'first_full_replay_pass': first_pass, 'last': row})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / '.probe.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (args.output / 'probe-summary.json').exists():
            train(args.output)


if __name__ == '__main__':
    main()
