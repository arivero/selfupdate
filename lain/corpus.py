"""Prepare chapter II and compute the exact finite-context prediction bounds."""

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from math import exp, fsum, log
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "runs" / "chapter2.json"
BOOK = "https://raw.githubusercontent.com/GITenberg/Don-Quijote_2000/7879f2c1653ec515d125f49b177c3ef7f596bc3f/2000-8.txt"
TOKENIZER = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/tokenizer.json"
BOS, EOS = 0, 1


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read_source(url, local):
    if local is not None:
        return local.read_bytes()
    with urlopen(url, timeout=30) as response:
        return response.read()


def extract_chapter(book):
    text = book.decode("latin-1").replace("\r\n", "\n")
    start = text.index("\nCapítulo II. Que trata de la primera salida") + 1
    stop = text.index("\nCapítulo III. Donde se cuenta la graciosa manera", start)
    paragraphs = re.split(r"\n{2,}", text[start:stop].strip())
    return "\n\n".join(p if p.startswith("   ") else " ".join(p.splitlines()) for p in paragraphs) + "\n"


def context_bounds(sequence):
    """Partition target positions by their preceding C symbols, stopping at exactness.

    At each C, prepend the newly visible symbol to the previous partition key.
    The out-of-range sentinel distinguishes short BOS-bearing prefixes.
    """
    targets = sequence[1:]
    groups = [0] * len(targets)
    bounds = []
    for context in range(1, len(sequence)):
        keys = {}
        counts = defaultdict(Counter)
        first = {}
        witness = None
        for i, target in enumerate(targets):
            previous = sequence[i + 1 - context] if i + 1 >= context else -1
            key = (groups[i], previous)
            group = keys.setdefault(key, len(keys))
            groups[i] = group
            counts[group][target] += 1
            j = first.setdefault(group, i)
            if witness is None and targets[j] != target:
                witness = [j, i]
        unavoidable = sum(n.total() - max(n.values()) for n in counts.values())
        nll = fsum(
            fsum(n * log(total / n) for n in hist.values())
            for hist in counts.values()
            for total in (hist.total(),)
        )
        bounds.append({
            "context": context,
            "ambiguous_contexts": sum(len(hist) > 1 for hist in counts.values()),
            "min_errors": unavoidable,
            "min_mean_nll": nll / len(targets),
            "min_perplexity": exp(nll / len(targets)),
            "witness_target_indices": witness,
        })
        if unavoidable == 0:
            return bounds
    raise ValueError("Sequence needs a unique BOS and at least one target")


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def prepare(output, book_path, tokenizer_path):
    from tokenizers import Tokenizer

    book = read_source(BOOK, book_path)
    tokenizer_bytes = read_source(TOKENIZER, tokenizer_path)
    chapter = extract_chapter(book)
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    token_ids = tokenizer.encode(chapter, add_special_tokens=False).ids
    if tokenizer.decode(token_ids, skip_special_tokens=False) != chapter:
        raise ValueError("Tokenizer does not round-trip the chapter")
    vocabulary = sorted(set(token_ids))
    compact = {token: i for i, token in enumerate(vocabulary, start=2)}
    sequence = [BOS, *(compact[token] for token in token_ids), EOS]
    bounds = context_bounds(sequence)
    corpus = {
        "book_sha256": sha256(book),
        "chapter_sha256": sha256(chapter.encode("utf-8")),
        "tokenizer_sha256": sha256(tokenizer_bytes),
        "original_ids": vocabulary,
        "sequence": sequence,
        "min_context": bounds[-1]["context"],
        "bounds": bounds,
    }
    write_json(output, corpus)
    output.with_suffix(".txt").write_text(chapter, encoding="utf-8")
    print(f"{len(token_ids)} chapter tokens, {len(vocabulary)} distinct, minimum context {corpus['min_context']}")
    print(json.dumps(bounds[-2:] if len(bounds) > 1 else bounds, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CORPUS)
    parser.add_argument("--book", type=Path, help="Use a local 2000-8.txt instead of downloading it")
    parser.add_argument("--tokenizer", type=Path, help="Use a local tokenizer.json")
    args = parser.parse_args()
    prepare(args.output, args.book, args.tokenizer)


if __name__ == "__main__":
    main()
