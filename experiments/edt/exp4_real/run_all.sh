#!/bin/bash
# Exp 4 batch: two shards with one thread each (2 threads in total).
#   bash run_all.sh SHARD      (SHARD = 0 or 1)
# Each task resumes from its CSV, so the script can be re-run.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=$1
for task in main capture branch noise; do
    python run.py topcow $task --shard $S 2 --threads 1
done
python run.py topcow affine --shard $S 2 --threads 1 \
    --methods edt edt_nomod edt_sym edt_c dice mi cham_skel cpd
python run.py topcow main --shard $S 2 --threads 1   # cases downloaded late
