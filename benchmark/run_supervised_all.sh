#!/usr/bin/env bash
# Fine-tune CamemBERT-bio on every benchmark x seed, skipping runs that already have results.
# Detached usage (survives logout):
#   setsid nohup benchmark/run_supervised_all.sh > benchmark/logs/run_all.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
GPU="${GPU:-1}"
for b in deft2021 quaero_emea quaero_medline; do
  for s in 1 2 3; do
    if [ -f "results/camembert-bio_${b}_seed${s}.json" ]; then
      echo "$(date +%T) skip $b seed $s (done)"
      continue
    fi
    echo "$(date +%T) start $b seed $s"
    if CUDA_VISIBLE_DEVICES="$GPU" ../.venv/bin/python train_supervised.py --benchmark "$b" --seed "$s" \
        > "logs/sup_${b}_${s}.log" 2>&1; then
      tail -1 "logs/sup_${b}_${s}.log"
    else
      echo "$(date +%T) FAILED $b seed $s (see logs/sup_${b}_${s}.log)"
    fi
  done
done
../.venv/bin/python summarize.py > results/SUMMARY.md 2>&1
echo "$(date +%T) ALL DONE -> results/SUMMARY.md"
