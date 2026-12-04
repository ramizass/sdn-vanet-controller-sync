#!/bin/bash
# run two training jobs in parallel: run_pair.sh "<args1>" "<args2>"
R=$(dirname $(readlink -f $0)); cd $R/v3; mkdir -p $R/tlogs3
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for a in "$1" "$2"; do (python3 train_v3.py $a > "$R/tlogs3/$(echo $a | tr ' ' '_').log" 2>&1; echo "finished $a $(date +%H:%M)") & done
wait; echo PAIRDONE
