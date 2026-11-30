#!/bin/zsh
# E22 sealed run (§5 step 5). Run ONCE, from the freeze commit, after
# verifying every hash below. Usage:
#   e22_sealed_run.sh <ncm_sudoku binary> <artifacts dir> <sealed dir>
# Writes everything under <artifacts dir>/sealed_results/.
set -eu
BIN=${1:?binary}; ART=${2:?artifacts dir}; SEAL=${3:?sealed dir}
OUT=$ART/sealed_results
[[ -e $OUT ]] && { echo "refusing: $OUT exists (the sealed set is single-use)"; exit 1; }

# Frozen inputs (E22 §5 freeze record).
check() { [[ $(shasum -a 256 "$1" | cut -d' ' -f1) == "$2" ]] || { echo "HASH MISMATCH: $1"; exit 1; }; }
check $SEAL/sealed_s1.tsv 20bb08d3033d2b473dd5c67adee2318f0626d14ae80d76da5a23ea89e338a5a2
check $ART/g1_ncm.bin     55d3ce80bd175c21a324663726c9a653b85af080cbc3540608f728051fc67f84
check $ART/g1_k1.bin      abd0f40c067c24f19c74fc10948ab408a8fba300884ecd41c82a918f07d36a66
check $ART/g1_mp.bin      2c6866594f1fdaf5bdc6782acbc0be6f20421c965d28320201e8f32f60d51824
check $ART/g1_ar.bin      e02399e807a206de85f074ee1fceebccf1bfdaa7c4046bbb7af6408633436177
check $ART/tok_d.bin      10fed0ef79d89199dca11bed8b065343ad85b61241b0ae0034bb9427d56fb9e2

mkdir $OUT
S=$SEAL/sealed_s1.tsv
$BIN baseline --data $S > $OUT/baseline.log 2>&1
# Pre-registered addition (G0 amendment): tokeniser exact reconstruction, counts only.
$BIN tok-eval --tok $ART/tok_d.bin --data $S > $OUT/tok_eval.log 2>&1
for v in ncm k1 mp; do
  $BIN eval --variant $v --tok $ART/tok_d.bin --model $ART/g1_$v.bin --clue-in 1 \
       --data $S --threads 8 --best-of 16 --temp 1.0 --per-board $OUT/$v.tsv > $OUT/$v.log 2>&1
done
$BIN eval --variant ar --model $ART/g1_ar.bin --clue-in 1 \
     --data $S --threads 8 --per-board $OUT/ar.tsv > $OUT/ar.log 2>&1
echo "sealed run complete $(date)" > $OUT/DONE
