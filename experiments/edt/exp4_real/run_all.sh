#!/bin/bash
# Exp 4 batch: two shards with one thread each (2 threads in total).
#   bash run_all.sh SHARD      (SHARD = 0 or 1)
# Each task resumes from its CSV, so the script can be re-run.
set -u
cd "$(dirname "$0")"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
S=$1
# stress tests: without cham_vox (redundant with cham_skel, ~30 s/run) and
# edt_mi (same as edt on the tuning cases), for CPU time
STRESS="edt edt_sym edt_c dice mi cham_skel cpd"
python run.py topcow main --shard $S 2 --threads 1
for task in capture branch noise; do
    python run.py topcow $task --shard $S 2 --threads 1 --methods $STRESS
done
python run.py topcow affine --shard $S 2 --threads 1 \
    --methods edt edt_nomod edt_sym edt_c dice mi cham_skel cpd
python run.py topcow main --shard $S 2 --threads 1   # cases downloaded late
# Lung250M-4B, after TopCoW: affine only (all methods), then affine + SVF
# for edt, cham_skel and cpd. The SVF step was stopped after one run
# (20 min, diverged with default regularisation): no CPU time left.
python run_lung.py affine --shard $S 2 --threads 1
python run_lung.py main --shard $S 2 --threads 1 --methods edt cham_skel cpd
