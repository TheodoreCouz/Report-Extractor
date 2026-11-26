#!/usr/bin/env bash
# Fine-tune DoctoModernBERT on every benchmark x seed (one benchmark per GPU, in parallel),
# skipping runs that already have results.
# Detached usage (survives logout):
#   setsid nohup benchmark/run_doctomodernbert.sh > benchmark/logs/run_doctomodernbert.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
MODEL=doctomodernbert

run_bench() {  # $1 = benchmark, $2 = GPU index
  local b="$1" gpu="$2"
  for s in 1 2 3; do
    if [ -f "results/${MODEL}_${b}_seed${s}.json" ]; then
      echo "$(date +%T) [$b] skip seed $s (done)"
      continue
    fi
    echo "$(date +%T) [$b] start seed $s on GPU $gpu"
    if CUDA_VISIBLE_DEVICES="$gpu" ../.venv/bin/python -u train_supervised.py --model "$MODEL" \
        --benchmark "$b" --seed "$s" > "logs/sup_${MODEL}_${b}_${s}.log" 2>&1; then
      echo "$(date +%T) [$b] $(tail -1 "logs/sup_${MODEL}_${b}_${s}.log")"
    else
      echo "$(date +%T) [$b] FAILED seed $s (see logs/sup_${MODEL}_${b}_${s}.log)"
    fi
  done
}

run_bench deft2021 "${GPU_DEFT:-0}" &
run_bench quaero_emea "${GPU_EMEA:-1}" &
run_bench quaero_medline "${GPU_MEDLINE:-3}" &
wait
echo "$(date +%T) ALL DONE"
