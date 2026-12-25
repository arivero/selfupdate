#!/bin/bash
# Builds ../paper5_room_after_all.pdf with the filter and header of paper 4 (needs pandoc and xelatex).
cd "$(dirname "$0")/.." && T=$(mktemp -d)
sed -e 's/pdftitle={How Much Fits}/pdftitle={Room After All}/' -e 's/pdfsubject={[^}]*}/pdfsubject={Larger models, and memories that do less harm}/' paper4_programs/header.tex > $T/header.tex
sed "s,blob/deployed-view/,blob/paper4-3060/," paper4_programs/filter.lua > $T/filter.lua
pandoc paper5_room_after_all.md -f markdown-implicit_figures+tex_math_dollars -t latex -s --pdf-engine=xelatex -V documentclass=article -V fontsize=11pt -V "header-includes=\usepackage{etoolbox}" -H $T/header.tex -L $T/filter.lua -o paper5_room_after_all.pdf 2>&1 | grep -v sandbox
rm -r $T
