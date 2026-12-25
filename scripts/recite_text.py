#!/usr/bin/env python
"""Write a text into memories, one block at a time, and recite it from one
request.

The text is cut into parts of 32 to 56 words. The first part answers "Recite
the text from the beginning"; every later part answers "How does the text go
on after «LAST EIGHT WORDS»?". The model therefore calls up each part with
the words it has just said itself. The teacher sees the part and some finished
recitations of it before the last request; the student sees only the request.

    python scripts/recite_text.py prepare --experiment E.yaml \\
        --text T.txt --memories 2
    # then, for each of the settings files that it writes (E_m0.yaml, ...):
    python scripts/build_teacher_cache.py --experiment E_m0.yaml
    python scripts/solve_block_memory.py --experiment E_m0.yaml \\
        --protect-weight 0.01
    python scripts/recite_text.py recite --experiment E.yaml --text T.txt \\
        --adapters runs/NAME_m*_solved/checkpoint

``sweep_blocks.py`` can take the place of ``solve_block_memory.py``: it holds
one block of the model at a time and also trains instead of solving.
If you change ``--first``, ``--next``, ``--end`` or ``--system`` for
``prepare``, give ``recite`` the same ones. ``recite`` stops where it loses
the thread and names the request that went wrong.

E.yaml needs ``mask: {mode: rag_system, compaction: remove}``, a model whose
chat template closes every turn with the same token (Qwen, SmolLM2), and
``model: {dtype: float32}`` for all steps: in 16-bit arithmetic one rounding
error can end a chain. With several memories, the one that finds the
request itself most likely is switched on: its teacher had seen that request
three times. See paper/paper4_how_much_fits.md. Nothing here trains.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch
import yaml

SYSTEM = "You are a helpful assistant."


def split(text: str, low: int, high: int) -> list[str]:
    """Cut after a sentence if possible, else after a clause, else anywhere."""
    words, parts, at = re.findall(r"\S+\s*", text), [], 0

    def quality(end: int) -> float:
        word = words[end - 1]
        return (4 * ("\n" in word) + 3 * bool(re.search(r"[.?!]\s*$", word))
                + 2 * bool(re.search(r"[;:]\s*$", word))
                + bool(re.search(r",\s*$", word)) + (end - at) / 1000)

    while len(words) - at > high:
        ends = range(at + low, min(at + high, len(words) - 12) + 1)
        end = max(ends, key=quality)
        parts.append("".join(words[at:end]))
        at = end
    return parts + ["".join(words[at:])]


class Requests:
    def __init__(self, tokenizer, args):
        from selfupdate.chatfmt import stop_token_id, system_memory_pieces

        self.tok, self.args = tokenizer, args
        self.pieces, self.stop = system_memory_pieces, stop_token_id(tokenizer)

    def after(self, said: str) -> str:
        return self.args.next.format(last=" ".join(said.split()[-8:]))

    def ids(self, text: str) -> list[int]:
        return self.tok.encode(text, add_special_tokens=False)

    def record(self, key: str, text: str, shown: int):
        """System turn, what only the teacher sees, the last request."""
        pre, mid = self.pieces(self.tok, key, self.args.system)
        if self.ids(mid)[0] != self.stop:
            raise SystemExit("this chat template closes its turns differently")
        if self.ids(mid + text) != self.ids(mid) + self.ids(text):
            raise SystemExit("this tokenizer joins the end of a request with "
                             "the text after it, so the finished recitations "
                             "would not look like the last request")
        hidden = f"\n\n{self.args.label}:\n{text}" + (mid + text) * shown
        return pre, hidden, mid


@torch.no_grad()
def teacher_errors(model, ask: Requests, key: str, text: str, shown: int):
    """Tokens of the true text that are not the teacher's first choice."""
    head = [i for part in ask.record(key, text, shown) for i in ask.ids(part)]
    tail = ask.ids(text) + [ask.stop]
    device = next(model.parameters()).device
    ids = torch.tensor([head + tail], device=device)
    first = model(input_ids=ids).logits[0, len(head) - 1:-1].argmax(-1)
    return int((first != ids[0, len(head):]).sum())


def plan(model, ask: Requests, text: str) -> list[dict]:
    """Every part with its key and as many finished recitations as the
    teacher needs to be right on every token."""
    parts = split(text, *ask.args.words)

    def key(i: int) -> str:
        return ask.after(parts[i - 1]) if i else ask.args.first

    def best(i: int):
        out = None
        for shown in dict.fromkeys((ask.args.shown, 4, 5, 2, 6)):
            wrong = teacher_errors(model, ask, key(i), parts[i], shown)
            out = min(out or (wrong, shown), (wrong, shown))
            if not wrong:
                break
        return out

    found = [best(i) for i in range(len(parts))]
    for i in range(1, len(parts)):
        # A first word that the teacher gets wrong is moved into the part
        # before it.
        words, before = re.findall(r"\S+\s*", parts[i]), parts[i - 1]
        for moved in (1, 2, 3, 4, 6, 8):
            if not found[i][0] or moved >= len(words):
                break
            parts[i - 1] = before + "".join(words[:moved])
            parts[i] = "".join(words[moved:])
            found[i - 1], found[i] = best(i - 1), best(i)
    rows = [dict(key=key(i), text=t, wrong=w, shown=s)
            for i, (t, (w, s)) in enumerate(zip(parts, found))]
    return rows + [dict(key=ask.after(parts[-1]), text=ask.args.end, wrong=0,
                        shown=ask.args.shown)]


def prepare(cfg, model, ask: Requests, args) -> None:
    text = Path(args.text).read_text(encoding="utf-8").strip()
    rows = plan(model, ask, text)
    assert "".join(r["text"] for r in rows[:-1]) == text
    size = -(-len(rows) // args.memories)
    source = Path(args.experiment)
    for g in range(args.memories):
        examples = Path(cfg.data.examples_path)
        examples = examples.with_name(f"{examples.stem}_m{g}.jsonl")
        examples.parent.mkdir(parents=True, exist_ok=True)
        with examples.open("w", encoding="utf-8") as out:
            for i, r in enumerate(rows[g * size:(g + 1) * size], g * size):
                pre, hidden, mid = ask.record(r["key"], r["text"], r["shown"])
                out.write(json.dumps({
                    "example_id": f"{i:04d}", "shared_prefix": pre,
                    "privileged": hidden, "shared_mid": mid, "answer": "",
                    "student_stub": "", "interleaved": None,
                    "question": r["key"], "answer_text": "",
                    "kind": "recitation", "target_lines": [0, 1],
                    "expected_answer_chars": len(r["text"]) + 40,
                    "rag_scope": "window", "corpus": "passages"},
                    ensure_ascii=False) + "\n")
        settings = yaml.safe_load(source.read_text(encoding="utf-8"))
        settings["run_name"] = f"{settings['run_name']}_m{g}"
        settings.setdefault("data", {})["examples_path"] = str(examples)
        target = source.with_name(f"{source.stem}_m{g}.yaml")
        target.write_text(yaml.safe_dump(settings, allow_unicode=True,
                                         sort_keys=False), encoding="utf-8")
        print(f"memory {g}: {target}")
    tokens = sum(len(ask.ids(r["text"])) for r in rows)
    print(f"{len(text.split())} words, {tokens} tokens, "
          f"{len(rows) - 1} parts; "
          f"tokens that the teacher itself gets wrong: "
          f"{sum(r['wrong'] for r in rows)}")


@torch.no_grad()
def recite(cfg, model, ask: Requests, args) -> None:
    from peft import PeftModel

    for g, folder in enumerate(args.adapters):
        if g:
            model.load_adapter(folder, adapter_name=f"m{g}")
        else:
            model = PeftModel.from_pretrained(model, folder, adapter_name="m0")
    model.eval()
    device = next(model.parameters()).device
    text = Path(args.text).read_text(encoding="utf-8").strip()
    a, key, said, used, asked = text.split(), ask.args.first, [], [], set()
    stopped = "the model said that the text ends"

    def go(ids, tokens):
        return model.generate(input_ids=ids, max_new_tokens=tokens,
                              attention_mask=torch.ones_like(ids),
                              do_sample=False, eos_token_id=ask.stop,
                              pad_token_id=ask.stop)

    while True:
        # A wrong word near the end of a part makes the next request one that
        # was never taught. Nothing good comes after that.
        if key in asked or len("".join(said).split()) > len(a) + 60:
            stopped = "lost: it repeats itself or says more than the text"
            break
        asked.add(key)
        pre, mid = ask.pieces(ask.tok, key, args.system)
        head, request = ask.ids(pre), ask.ids(mid)
        ids = torch.tensor([head + request], device=device)
        known = []
        for g in range(len(args.adapters)):
            model.set_adapter(f"m{g}")
            logits = model(input_ids=ids).logits[0, len(head) - 1:-1]
            known.append(float(logits.float().log_softmax(-1).gather(
                1, ids[0, len(head):, None]).sum()))
        used.append(max(range(len(known)), key=known.__getitem__))
        model.set_adapter(f"m{used[-1]}")
        row = go(ids, args.part_tokens)[0, ids.shape[1]:].tolist()
        ended = ask.stop in row
        row = row[:row.index(ask.stop)] if ended else row
        part = ask.tok.decode(row, skip_special_tokens=True,
                              clean_up_tokenization_spaces=False)
        if part.strip() == args.end:
            break
        said.append(part)
        print(part, end="", flush=True)
        if not ended or not part.strip():
            stopped = (f"lost: no end within {args.part_tokens} tokens"
                       if not ended else "lost: no answer") + f" to: {key}"
            break
        key = ask.after(part)
    got = "".join(said)
    b = got.split()
    same = sum(m.size for m in difflib.SequenceMatcher(
        None, a, b, autojunk=False).get_matching_blocks())
    start = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                 min(len(a), len(b)))
    out = Path("runs") / f"{cfg.run_name}_recited.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text(got, encoding="utf-8")
    print("\n")
    print(json.dumps(dict(words=len(a), words_right=same, words_said=len(b),
                          right_up_to_word=start, identical=got == text,
                          stopped=stopped, parts_said=len(said),
                          memory_of_each_part=used, file=str(out)), indent=1,
                     ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("step", choices=("prepare", "recite"))
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--memories", type=int, default=1)
    ap.add_argument("--adapters", nargs="+", default=[])
    ap.add_argument("--shown", type=int, default=3,
                    help="finished recitations in the teacher's prompt")
    ap.add_argument("--words", type=int, nargs=2, default=(32, 56),
                    help="shortest and longest part")
    ap.add_argument("--system", default=SYSTEM)
    ap.add_argument("--label", default="Texto")
    ap.add_argument("--first", default="Recita el texto desde el principio.")
    ap.add_argument("--next",
                    default="¿Cómo sigue el texto después de «{last}»?")
    ap.add_argument("--end", default="Fin del texto.")
    ap.add_argument("--part-tokens", type=int, default=256)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    from selfupdate.config import load_config

    cfg = load_config(args.config, args.experiment)
    ask = Requests(AutoTokenizer.from_pretrained(cfg.model.name), args)
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name, dtype=getattr(torch, cfg.model.dtype)
    ).to(cfg.model.device).eval()
    (prepare if args.step == "prepare" else recite)(cfg, model, ask, args)


if __name__ == "__main__":
    main()
