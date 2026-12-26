"""The whole program with the quick training step and by the book (--by-the-book), with the same random numbers: the adapters must be the same up to
rounding, wherever the states wait. usage: quick_against_book.py MODEL_FOLDER ORDINARY.txt [SWEEP]"""
import json, subprocess, sys, tempfile
from pathlib import Path

import numpy as np

from restart import TEXTS, tensors

SWEEP = sys.argv[3] if len(sys.argv) > 3 else str(Path(__file__).resolve().parents[1] / "sweep")

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as t:
        t = Path(t); (t / "texts.jsonl").write_text("".join(json.dumps(dict(text=x)) + "\n" for x in TEXTS)); good = True
        run = lambda out, *how: subprocess.run([SWEEP, sys.argv[1], t / "texts.jsonl", t / out, "--steps", "20", "--batch", "2", "--blocks", "2-3", "--windows", "24", "--ordinary", sys.argv[2], *how], capture_output=True, text=True, errors="replace", check=True)
        far = lambda a, b: np.sqrt(sum(float(((a[k] - b[k]).astype(np.float64)**2).sum()) for k in a) / sum(float((a[k].astype(np.float64)**2).sum()) for k in a))
        run("book", "--exact", "--by-the-book"); book = tensors(t / "book")
        for name, how, most in (("32 bits", ["--exact"], 2e-5), ("32 bits, states in main memory", ["--exact", "--states", "ram"], 2e-5), ("TF32", [], 5e-3), ("bfloat16", ["--brief"], 5e-2), ("rank 8, by the book in TF32", None, 5e-3)):
            if how is None: run("small_book", "--rank", "8", "--by-the-book"); run("small", "--rank", "8"); e = far(tensors(t / "small_book"), tensors(t / "small"))
            else: run("quick", *how); e = far(book, tensors(t / "quick"))
            ok = e < most; good &= ok; print(f"  {name}: adapters differ by {e:.1e} {'' if ok else 'FAIL'}")
    print("quick step against the book:", "PASS" if good else "FAIL"); sys.exit(int(not good))
