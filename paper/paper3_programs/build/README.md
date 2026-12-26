# From the results to the PDF of paper 3

`build.sh` draws the three figures from the numbers in [`paper3_data`](../../paper3_data/README.md) and turns
[`paper3_recite_then_read.md`](../../paper3_recite_then_read.md) into a PDF of nine pages. From the folder `paper/paper3_programs`:

```bash
bash build/build.sh             # writes build/paper3_recite_then_read.pdf; another name can be given
```

It needs Python with `matplotlib`, `pandoc`, and `xelatex` with the Latin Modern fonts. The figures are set in Fira Sans; if that font is
missing, matplotlib takes another one.

| File | What it does |
|---|---|
| `figs.py` | draws the figures into `build/figs` |
| `filter.lua`, `header.tex` | widths of the tables, and the layout of the pages |
