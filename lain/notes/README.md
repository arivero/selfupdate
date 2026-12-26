# How small can a GPT be and still know a chapter by heart? (2 to 4 December 2026)

These notes belong to [`lain`](../README.md). There very small GPTs start from random numbers and learn a single text, chapter II of *Don
Quijote* (3,696 tokens). Three things vary: how many of the last tokens a model sees, how wide it is, and how many layers it has. A model
passes if it writes the whole chapter from an empty start without an error and is nearly certain of every token.

## What came out

- **Nine tokens are enough, eight are not.** Whoever sees the last nine tokens of this chapter always knows the next one. With eight, three
  places stay ambiguous. This follows from the text alone.
- **The size.** The GPTs were trained in the ordinary way, through all layers at once. The method of this repository teaches every block
  alone, so these runs do not count among its results, and their numbers stand only in the final report, under
  ["Smallest observed passes"](chapter2-final-report.md#smallest-observed-passes). It covers 566 trials and compares the weights with the
  5,485 bytes that `gzip` needs for the chapter. One trial, 96 layers of width 2, had no outcome when the report was written.

## Files

| Files | What they are |
|---|---|
| `chapter2-final-report.md`, `.pdf`, `chapter2-final-context-*.png` | 4 December: everything together. Read this one |
| `chapter2-final-results.csv` | one line for every trial |
| `chapter2-first-results.md`, `.pdf` | 2 December, 9:30: why nine tokens, how a model passes, the first half of the trials |
| `chapter2-noon-progress.*`, `chapter2-evening-contours.*`, `chapter2-contour-context-*.png` | the state at 12:00 and at 17:00 of the same day |
| `chapter2-prefix-probe.py`, `chapter2-final-prefix-metrics.csv` | does a model that sees 64 tokens rely on the last nine, or on what stands before them? |

## How to repeat it

On an NVIDIA card (an RTX 3060 was used), from the root of the repository. The first command fetches the text and the tokenizer; the values
for the second one are in any line of `chapter2-final-results.csv`:

```bash
python -m lain.corpus
python -m lain.sweep --contexts C --widths W --layers L --steps STEPS --lr RATE --seeds SEED --eval-every 250
PYTHONPATH=. python lain/notes/chapter2-prefix-probe.py --output lain/runs/prefix-probe
```
