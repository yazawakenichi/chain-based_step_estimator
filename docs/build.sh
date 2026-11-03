#!/bin/bash
# docs/<名前>.tex を PDF にする (upLaTeX + dvipdfmx)。名前の既定は report。
#   bash docs/build.sh            → docs/report.pdf
#   bash docs/build.sh 1104       → docs/1104.pdf
# 図を作り直すときは先に python3 docs/make_figs.py (1104 は docs/make_explainer_figs.py も)
set -e
cd "$(dirname "${BASH_SOURCE[0]}")"
name=${1:-report}
for _ in 1 2 3; do
    uplatex -interaction=nonstopmode -halt-on-error "$name.tex" > build.log
    grep -q 'Rerun to get' build.log || break
done
dvipdfmx -q "$name.dvi"
echo "docs/$name.pdf"
