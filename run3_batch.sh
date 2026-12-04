#!/bin/bash
# usage: run3_batch.sh <P> <jobfile>   ; jobfile lines: "<policy> <scenario> <run> <label> [MP]"
R=$(dirname $(readlink -f $0)); cd $R
cat $2 | xargs -P $1 -L 1 bash -c '[ -f v3/results/$3.csv ] || MP=$4 OMP_NUM_THREADS=1 python3 run_v3.py '"$R"'/v3 $0 $1 $2 $3 > '"$R"'/logs3/$3.log 2>&1 || echo FAIL $3'
echo ALLDONE
