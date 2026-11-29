#!/usr/bin/env bash
# Assemble submission/: final paper + supplement PDFs, Overleaf zip (clean-unzip tested by package.sh), and
# release_CVShapley.zip (files to upload to \suppurl). Run after ./build.sh.
set -e
cd "$(dirname "$0")/.."
OUT=submission; mkdir -p $OUT
cp manuscript/main.pdf $OUT/BlockSys2027_CVShapley.pdf
cp supplementary/supplement.pdf $OUT/BlockSys2027_CVShapley_supplement.pdf
bash code/package.sh
cp BlockSys2027_CVShapley_overleaf.zip $OUT/
# ---- release archive
ST=$OUT/.stage; rm -rf $ST; mkdir -p $ST/code/flv $ST/code/chain $ST/experiments $ST/logs $ST/results/summary $ST/results/scal \
  $ST/results/chain $ST/results/offline $ST/manuscript $ST/figures_src
cp $OUT/README_release.md $ST/
cp $OUT/BlockSys2027_CVShapley_supplement.pdf $ST/
cp code/*.py code/*.sh $ST/code/; cp code/flv/*.py $ST/code/flv/; cp code/chain/*.py code/chain/RewardLedger.sol $ST/code/chain/
cp experiments/*.md $ST/experiments/; cp logs/prereg_hash.txt $ST/logs/
cp results/summary/*.json $ST/results/summary/; cp results/scal/*.json $ST/results/scal/; cp results/chain/*.json $ST/results/chain/
cp results/offline/fmnist_mlp_mixed_s0_6fd9576ab7a1_acc.npz $ST/results/offline/
cp manuscript/numbers.tex $ST/manuscript/
cp figures_src/make_figures.py figures_src/fig_overview.tex $ST/figures_src/
cp /home/zyc/auto/research/_shared/figstyle.py /home/zyc/auto/research/_shared/numbers_io.py $ST/figures_src/
cp build.sh $ST/
# protocol file must be byte-identical to the hashed one
H=$(sha256sum $ST/experiments/preregistration.md | cut -d' ' -f1); grep -q "$H" logs/prereg_hash.txt || { echo "PROTOCOL HASH MISMATCH"; exit 1; }
# secrets and e-mail scan over every staged text file (binary npz/pdf excluded)
TXT=$(find $ST -type f ! -name "*.npz" ! -name "*.pdf" ! -name make_submission.sh)  # the scanner itself holds the patterns
if grep -n -i -E "api[_-]?key|secret|passw|token|bearer|BEGIN [A-Z ]*PRIVATE KEY|private[_-]?key|sk-[A-Za-z0-9]{20}|ghp_[A-Za-z0-9]{20}|hf_[A-Za-z0-9]{20}|AKIA[0-9A-Z]{16}" $TXT > $OUT/.scan_secrets.txt; then
  echo "SECRET-LIKE STRINGS FOUND (review):"; cat $OUT/.scan_secrets.txt; exit 1; fi
if grep -n -E "[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}" $TXT > $OUT/.scan_mail.txt; then
  echo "E-MAIL ADDRESSES FOUND (review):"; cat $OUT/.scan_mail.txt; exit 1; fi
rm -f $OUT/.scan_secrets.txt $OUT/.scan_mail.txt
find $ST -name __pycache__ -prune -exec rm -rf {} +
Z=$OUT/release_CVShapley.zip; rm -f $Z
(cd $ST && zip -q -r -9 ../release_CVShapley.zip .)
rm -rf $ST
echo "release: $Z ($(du -h $Z | cut -f1)), $(unzip -l $Z | tail -1 | awk '{print $2}') files"
ls -la $OUT
