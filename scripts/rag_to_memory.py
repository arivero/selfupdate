#!/usr/bin/env python
"""Does the ability to answer from a passage survive as memory?

The experiment of paper/paper3_recite_then_read.md for any chat model. The
passages file has one JSON object per line:

    {"id": "...", "topic": "function problems", "passage": "...",
     "questions": [{"question": "...", "answers": ["..."],
                    "teach": false, "reworded": "..."}]}

``teach`` and ``reworded`` are optional. Four steps, with one YAML
(``mask: {mode: rag_system, compaction: remove}``):

    python scripts/rag_to_memory.py prepare --experiment E.yaml \\
        --passages P.jsonl
    python scripts/build_teacher_cache.py --experiment E.yaml
    python scripts/solve_block_memory.py --experiment E.yaml  # or train.py
    python scripts/rag_to_memory.py score --experiment E.yaml \\
        --passages P.jsonl --adapter runs/RUN_NAME_solved/checkpoint

``prepare`` writes the YAML's ``data.examples_path``. With ``--teach
recitation`` (default) the only thing taught is "Repeat the text about TOPIC
word for word"; with ``--teach questions`` it is the questions marked
``teach``. ``score`` asks every question without the passage: directly, after
the model has recited the passage with its memory on, and the same with the
memory switched off while it reads. It also lets the untouched model find the
passage: by the topic alone, or by looking through all recitations. An answer is
right when it contains one of ``answers``. Scoring only: nothing here trains.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import re
import string
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import torch

SYSTEM = "You are a helpful assistant."
MEMORY = "\n\nYou remember this text word for word:\n{passage}"
RECITE = "Repeat the text about {topic} word for word."
BY_TOPIC = "Ask a question about {topic}."
BY_TEXT = "Ask a question about this text."


def normal(text: str) -> str:
    """SQuAD's normalization: case, punctuation and articles do not count."""
    text = "".join(c for c in text.lower() if c not in string.punctuation)
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


def right(answers, text: str) -> bool:
    return any(normal(a) and normal(a) in normal(text) for a in answers)


class Chat:
    """Prompts in the model's own template, with the passage in the system
    turn or without it, as the trainer builds them."""

    def __init__(self, tokenizer, args):
        from selfupdate.chatfmt import stop_token_id, system_memory_pieces

        self.tok, self.args = tokenizer, args
        self.pieces = system_memory_pieces
        self.stop = stop_token_id(tokenizer)

    def record(self, question: str, passage: str | None):
        pre, mid = self.pieces(self.tok, question, self.args.system)
        memory = self.args.memory.format(passage=passage) if passage else ""
        return pre, memory, mid

    def ids(self, question: str, passage: str | None = None) -> list[int]:
        return [i for part in self.record(question, passage)
                for i in self.tok.encode(part, add_special_tokens=False)]

    @torch.no_grad()
    def answers(self, model, prompts, tokens: int) -> list[str]:
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        out = [""] * len(prompts)
        device = next(model.parameters()).device
        for start in range(0, len(order), self.args.batch):
            part = order[start:start + self.args.batch]
            width = max(len(prompts[i]) for i in part)
            pads = [width - len(prompts[i]) for i in part]
            ids = torch.tensor([[self.stop] * p + prompts[i]
                                for p, i in zip(pads, part)], device=device)
            mask = torch.tensor([[0] * p + [1] * (width - p) for p in pads],
                                device=device)
            got = model.generate(
                input_ids=ids, attention_mask=mask, do_sample=False,
                max_new_tokens=tokens, eos_token_id=self.stop,
                pad_token_id=self.stop)[:, width:].tolist()
            for i, row in zip(part, got):
                row = row[:row.index(self.stop)] if self.stop in row else row
                out[i] = self.tok.decode(row, skip_special_tokens=True).strip()
        return out

    @torch.no_grad()
    def likelihood(self, model, question: str, prompt: str,
                   passage: str | None = None) -> float:
        """Of the question as the answer to this prompt."""
        head = self.ids(prompt, passage)
        tail = self.tok.encode(question, add_special_tokens=False)
        device = next(model.parameters()).device
        logits = model(input_ids=torch.tensor([head + tail], device=device)
                       ).logits[0, len(head) - 1:-1].float().log_softmax(-1)
        rows = torch.arange(len(tail), device=device)
        return float(logits[rows, torch.tensor(tail, device=device)].sum())


def prepare(cfg, chat: Chat, passages, teach: str) -> None:
    rows = []
    for p in passages:
        if teach == "recitation":
            asked = [(chat.args.recite.format(topic=p["topic"]),
                      len(p["passage"]))]
        else:
            asked = [(q["question"], 100) for q in p["questions"]
                     if q.get("teach")]
        for question, chars in asked:
            pre, memory, mid = chat.record(question, p["passage"])
            rows.append({
                "example_id": f"{len(rows):04d}-{p['id']}",
                "shared_prefix": pre, "privileged": memory, "shared_mid": mid,
                "answer": "", "student_stub": "", "interleaved": None,
                "question": question, "answer_text": "", "kind": teach,
                "target_lines": [0, 1], "expected_answer_chars": chars,
                "rag_scope": "window", "corpus": "passages"})
    path = Path(cfg.data.examples_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                            for r in rows), encoding="utf-8")
    print(f"{len(rows)} items -> {path}")


def score(cfg, chat: Chat, passages, adapter: str | None) -> dict:
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model.name, dtype=getattr(torch, cfg.model.dtype)
    ).to(cfg.model.device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    untouched = model.disable_adapter if adapter else contextlib.nullcontext

    asked = [(i, q) for i, p in enumerate(passages) for q in p["questions"]]
    texts = [p["passage"].strip() for p in passages]

    def ask(chosen, field="question", text=None, off=False):
        prompts = [chat.ids(q[field], text[k] if text else None)
                   for k, (_, q) in chosen]
        with untouched() if off else contextlib.nullcontext():
            got = chat.answers(model, prompts, chat.args.answer_tokens)
        hits = sum(right(q["answers"], a)
                   for (_, (_, q)), a in zip(chosen, got))
        return f"{hits}/{len(chosen)}"

    every = list(enumerate(asked))
    taught = [x for x in every if x[1][1].get("teach")]
    other = [x for x in every if not x[1][1].get("teach")]
    true = [texts[i] for i, _ in asked]
    result = {"passages": len(passages), "questions": len(asked),
              "untouched_with_passage": ask(every, text=true, off=True)}
    for name, group in (("taught", taught), ("never_taught", other)):
        if group:
            result[f"{name}_direct"] = ask(group)
    reworded = [x for x in every if x[1][1].get("reworded")]
    if reworded:
        result["reworded_direct"] = ask(reworded, "reworded")

    recited = [a.strip('"') for a in chat.answers(
        model, [chat.ids(chat.args.recite.format(topic=p["topic"]))
                for p in passages], chat.args.recite_tokens)]
    exact = [a == t for a, t in zip(recited, texts)]
    own = [recited[i] for i, _ in asked]
    result["recited_exactly"] = f"{sum(exact)}/{len(passages)}"
    result["recite_then_read_memory_on"] = ask(every, text=own)
    result["recite_then_read_memory_off"] = ask(every, text=own, off=True)

    ways = {
        "by_topic": [(chat.args.by_topic.format(topic=p["topic"]), None)
                     for p in passages],
        "by_looking_through_all": [(chat.args.by_text, text)
                                   for text in recited]}
    for name, keys in ways.items():
        with untouched():
            picks = [max(range(len(keys)), key=[
                chat.likelihood(model, q["question"], *key)
                for key in keys].__getitem__) for _, q in asked]
        found = sum(k == i for k, (i, _) in zip(picks, asked))
        result[f"passage_found_{name}"] = f"{found}/{len(asked)}"
        result[f"find_recite_read_{name}"] = ask(
            every, text=[recited[k] for k in picks], off=True)
    result["not_recited_exactly"] = [
        p["topic"] for p, ok in zip(passages, exact) if not ok]
    return result


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("step", choices=("prepare", "score"))
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--passages", required=True)
    ap.add_argument("--teach", choices=("recitation", "questions"),
                    default="recitation")
    ap.add_argument("--adapter", help="omit it to score the untouched model")
    ap.add_argument("--system", default=SYSTEM)
    ap.add_argument("--memory", default=MEMORY)
    ap.add_argument("--recite", default=RECITE)
    ap.add_argument("--by-topic", default=BY_TOPIC)
    ap.add_argument("--by-text", default=BY_TEXT)
    ap.add_argument("--answer-tokens", type=int, default=40)
    ap.add_argument("--recite-tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1,
                    help="prompts at a time; padding a batch changes some "
                         "answers in 16-bit arithmetic")
    args = ap.parse_args()

    from transformers import AutoTokenizer

    from selfupdate.config import load_config

    cfg = load_config(args.config, args.experiment)
    chat = Chat(AutoTokenizer.from_pretrained(cfg.model.name), args)
    passages = [json.loads(line) for line in
                Path(args.passages).read_text(encoding="utf-8").splitlines()
                if line.strip()]
    if args.step == "prepare":
        prepare(cfg, chat, passages, args.teach)
    else:
        print(json.dumps(score(cfg, chat, passages, args.adapter), indent=1,
                         ensure_ascii=False))


if __name__ == "__main__":
    main()
