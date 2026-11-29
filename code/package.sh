#!/usr/bin/env bash
# Build the flat Overleaf zip from manuscript/ (no aux/log/bak files) and test that it compiles from a clean unzip
# to the same page count and the same text as the official PDF.
set -e
cd /home/zyc/auto/research/2026-11-19_blocksys27_flvalue
Z=BlockSys2027_CVShapley_overleaf.zip
rm -f $Z
(cd manuscript && zip -q -r ../$Z main.tex authors.tex sec_*.tex tab_*.tex numbers.tex refs.bib llncs.cls splncs04.bst aliascnt.sty \
   figures/fig_overview.pdf figures/fig_budget_acc.pdf figures/fig_why_scal.pdf)
T=$(mktemp -d /tmp/claude-0/b3zip.XXXX); unzip -q $Z -d $T
/home/zyc/auto/research/_shared/texbuild.sh $T main
echo "zip pages: $(pdfinfo $T/main.pdf | grep Pages | awk '{print $2}')  official: $(pdfinfo manuscript/main.pdf | grep Pages | awk '{print $2}')"
pdftotext $T/main.pdf $T/a.txt; pdftotext manuscript/main.pdf $T/b.txt
if cmp -s $T/a.txt $T/b.txt; then echo "text identical"; else echo "TEXT DIFFERS"; diff $T/a.txt $T/b.txt | head; exit 1; fi
echo "zip ok: $Z ($(du -h $Z | cut -f1)); files: $(unzip -l $Z | tail -1)"
rm -rf $T
