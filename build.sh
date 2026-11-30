#!/usr/bin/env bash
# Round 3: rebuild analysis, numbers, figures, tables and both PDFs from the result files, then run all checks.
# Inputs (all local): results/heldout/{bench,live,tables}, results/chain/gas_calm.json.
set -e
cd "$(dirname "$0")"
PY=$SHARED/venv/bin/python
SH=$SHARED
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
H=results/heldout
mkdir -p review
# confirmatory analysis (pre-specified, experiments/prespec_r3.md); group A excludes the ResNet-18 tables of group B
python3 code/r3/an_confirm.py $H/confirm.json \
  "A=$H/bench/lgK_fmnist_*.json" "A=$H/bench/lgK_mnist_*.json" "A=$H/bench/lgK_cifar10_mixed_*.json" "A=$H/bench/lgK_cifar10_noniid_*.json" \
  "A=$H/bench/lgK_adult_*.json" "A=$H/bench/lgK_svhn_*.json" "B=$H/bench/lgK_cifar10_r18m_*.json" "C=$H/live/live_*.json" > review/an_confirm.txt
python3 code/r3/an_time_ho.py > review/an_time_ho.txt
python3 code/r3/an_fr.py $H/fr.json "$H/bench/lgK_fmnist_mixed_*.json" "$H/bench/lgK_mnist_mixed_*.json" "$H/bench/lgK_cifar10_mixed_*.json" "$H/bench/lgK_adult_mixed_*.json" "$H/bench/lgK_svhn_mixed_*.json" > review/an_fr.txt
# POST-HOC comparisons on the held-out n=10 tables (run after the confirmation), predictive check
P4=$H/posthoc_r4
python3 code/r4/an_r4.py $P4/an_r4_ho.json "A=$P4/lgK_fmnist_*.json" "A=$P4/lgK_mnist_*.json" "A=$P4/lgK_cifar10_mixed_*.json" "A=$P4/lgK_cifar10_noniid_*.json" \
  "A=$P4/lgK_adult_*.json" "A=$P4/lgK_svhn_*.json" "B=$P4/lgK_cifar10_r18m_*.json" $(ls $H/posthoc_r4_live/live_*.json >/dev/null 2>&1 && echo "C=$H/posthoc_r4_live/live_*.json") > review/an_r4_ho.txt
python3 code/r4/consistency.py > review/consistency_r4.txt
python3 code/r4/an_pred.py $P4/predcheck_ho.json r18m notr18 > review/an_pred_ho.txt
python3 code/r4/an_pred.py results/r4dev/predcheck_dev.json > review/an_pred_dev.txt
# POST-HOC settlement metrics on the stored held-out estimates; ridge sensitivity (lam_r5.json, code/r4/lam_r5.py, run once)
python3 code/r4/metrics_r5.py $H/posthoc_r5/metrics_r5.json > review/metrics_r5.txt
# POST-HOC same-information baseline (fit all; code/r5/bench_lsall.py run once on dev, then held-out tables)
python3 code/r5/an_lsall.py $H/posthoc_r6/an_lsall_ho.json "A=$H/posthoc_r6/ls_lgK_*.json!r18m" "B=$H/posthoc_r6/ls_lgK_cifar10_r18m_*.json" > review/an_lsall_ho.txt
python3 code/r3/write_numbers_r3.py
python3 code/r3/supp_tables.py
python3 code/r4/supp_tables_r4.py
$PY figures_src/make_figures_r3.py
bash $SH/tikzbuild.sh "$PWD/figures_src/fig_overview.tex" > /dev/null && cp figures_src/fig_overview.pdf manuscript/figures/fig_overview.pdf
$SH/texbuild.sh manuscript main
cp manuscript/figures/fig_time.pdf supplementary/fig_time.pdf; cp manuscript/numbers.tex supplementary/numbers.tex; cp manuscript/refs.bib supplementary/refs.bib; cp manuscript/authors.tex supplementary/authors.tex
$SH/texbuild.sh supplementary supplement
cp manuscript/main.pdf BlockSys2027_CALM.pdf
echo "== checks"
echo "pages: $(pdfinfo manuscript/main.pdf | grep Pages)  size: $(pdfinfo manuscript/main.pdf | grep "Page size")  supplement size: $(pdfinfo supplementary/supplement.pdf | grep "Page size")"
python3 $SH/pagefill.py manuscript/main.pdf --limit 14 || true
echo "TBD in PDF: $(pdftotext manuscript/main.pdf - | grep -c TBD || true) (supplement: $(pdftotext supplementary/supplement.pdf - | grep -c TBD || true))"
echo "undefined refs/cites: $(grep -c -E 'Warning: (Citation|Reference).*undefined' manuscript/main.log || true) (supplement: $(grep -c -E 'Warning: (Citation|Reference).*undefined' supplementary/supplement.log || true))"
echo "overfull: $(grep -c Overfull manuscript/main.log || true) (supplement: $(grep -c Overfull supplementary/supplement.log || true))"
echo "empty keys: $(grep -c '\\defres{[^}]*}{}' manuscript/numbers.tex || true)"
python3 $SH/figwords.py figures_src/fig_overview.pdf || true
python3 $SH/figwords.py --plot manuscript/figures/fig_budget.pdf manuscript/figures/fig_time.pdf || true
python3 code/r3/verify_numbers_r3.py > review/verify_numbers.txt 2>&1 || true; grep -v "^  claim ok" review/verify_numbers.txt | tail -8
