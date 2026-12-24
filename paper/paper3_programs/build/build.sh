#!/bin/bash
# md -> PDF. Needs pandoc, xelatex with Latin Modern, matplotlib and the Fira Sans font. usage: bash build.sh [OUT.pdf]
cd "$(dirname "$0")" && python3 figs.py && pandoc ../../paper3_recite_then_read.md -f markdown-implicit_figures+tex_math_dollars -t latex -s --pdf-engine=xelatex \
    -V documentclass=article -V fontsize=11pt -V "header-includes=\usepackage{etoolbox}" -H header.tex -L filter.lua -o "${1:-paper3_recite_then_read.pdf}"
