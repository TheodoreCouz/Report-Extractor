#!/usr/bin/env bash
# Fine-tune DoctoBERT and TransBERT-bio on every benchmark x seed (one model per GPU, in parallel),
# skipping runs that already have results, then rebuild results/SUMMARY.md and the comparison plot.
# Detached usage (survives logout):
#   setsid nohup benchmark/run_compare_models.sh > benchmark/logs/run_compare_models.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"

run_model() {  # $1 = model key (train_supervised.py --model), $2 = GPU index
  local model="$1" gpu="$2"
  for b in deft2021 quaero_emea quaero_medline; do
    for s in 1 2 3; do
      if [ -f "results/${model}_${b}_seed${s}.json" ]; then
        echo "$(date +%T) [$model] skip $b seed $s (done)"
        continue
      fi
      echo "$(date +%T) [$model] start $b seed $s on GPU $gpu"
      if CUDA_VISIBLE_DEVICES="$gpu" ../.venv/bin/python -u train_supervised.py --model "$model" \
          --benchmark "$b" --seed "$s" > "logs/sup_${model}_${b}_${s}.log" 2>&1; then
        echo "$(date +%T) [$model] $(tail -1 "logs/sup_${model}_${b}_${s}.log")"
      else
        echo "$(date +%T) [$model] FAILED $b seed $s (see logs/sup_${model}_${b}_${s}.log)"
      fi
    done
  done
}

run_model doctobert "${GPU_DOCTOBERT:-0}" &
run_model transbert "${GPU_TRANSBERT:-1}" &
wait

../.venv/bin/python summarize.py > results/SUMMARY.md 2>&1
../.venv/bin/python plot_results.py
echo "$(date +%T) ALL DONE -> results/SUMMARY.md, results/results.png, results/results.pdf"
