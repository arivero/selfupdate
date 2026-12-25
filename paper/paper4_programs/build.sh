# usage: build.sh in.md out.pdf   (run in the folder that holds figs/)
pandoc "$1" -f markdown-implicit_figures+tex_math_dollars -t latex -s --pdf-engine=xelatex -V documentclass=article -V fontsize=11pt -V "header-includes=\usepackage{etoolbox}" -H header.tex -L filter.lua -o "$2" 2>&1 | grep -v sandbox
