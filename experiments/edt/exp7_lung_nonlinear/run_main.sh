#!/bin/bash
# Exp 7 main run: 2 processes x 2 threads, each restarted every 5 jobs
# (memory growth); logs in /home/user/data/exp7/logs.
cd "$(dirname "$0")"
export NI_COMPILED_BACKEND=C OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for i in 0 1; do
  ( while true; do
      python -u run.py main --shard $i 2 --threads 2 --max-jobs 5 "$@"
      [ $? -eq 3 ] || break
    done ) >> /home/user/data/exp7/logs/main_$i.log 2>&1 &
done
wait
