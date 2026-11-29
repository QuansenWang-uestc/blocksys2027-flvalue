#!/usr/bin/env bash
# Rebuild numbers, figures and the PDFs from the result files, then run all checks (round 2).
set -e
cd "$(dirname "$0")"
PY=/home/zyc/auto/research/_shared/venv/bin/python
SH=/home/zyc/auto/research/_shared
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
(cd code && $PY analyze.py test "*_s[0-4]_*.npz" > ../review/analyze_test.txt)
(cd code && $PY resid_analysis.py > ../review/resid_analysis.txt)
(cd code && $PY analyze_sens.py > ../review/analyze_sens.txt)
$PY code/write_numbers.py
$PY figures_src/make_figures.py
bash $SH/tikzbuild.sh "$PWD/figures_src/fig_overview.tex" > /dev/null && cp figures_src/fig_overview.pdf manuscript/figures/fig_overview.pdf
$SH/texbuild.sh manuscript main
cp manuscript/numbers.tex supplementary/numbers.tex; cp manuscript/refs.bib supplementary/refs.bib; cp manuscript/authors.tex supplementary/authors.tex
$SH/texbuild.sh supplementary supplement
cp manuscript/main.pdf BlockSys2027_CVShapley.pdf
echo "== checks"
echo "pages: $(pdfinfo manuscript/main.pdf | grep Pages)"
python3 $SH/pagefill.py manuscript/main.pdf --limit 14 || true
echo "TBD in PDF: $(pdftotext manuscript/main.pdf - | grep -c TBD || true) (supplement: $(pdftotext supplementary/supplement.pdf - | grep -c TBD || true))"
echo "undefined refs/cites: $(grep -c -E 'Warning: (Citation|Reference).*undefined' manuscript/main.log || true)"
echo "overfull: $(grep -c Overfull manuscript/main.log || true) (supplement: $(grep -c Overfull supplementary/supplement.log || true))"
echo "empty keys: $(grep -c '\\defres{[^}]*}{}' manuscript/numbers.tex || true)"
echo "watermarks: $(pdftotext manuscript/main.pdf - | grep -c -i 'EXPECTED VALUES' || true)"
python3 $SH/figwords.py figures_src/fig_overview.pdf
python3 $SH/figwords.py --plot manuscript/figures/fig_budget_acc.pdf manuscript/figures/fig_why_scal.pdf
$PY code/verify_numbers.py > review/verify_numbers.txt 2>&1 || true; grep -v "^  claim ok" review/verify_numbers.txt | head -8
