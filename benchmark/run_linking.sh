#!/usr/bin/env bash
# Fine-tune the 3 encoders on DEFT2021 in the linking schema (CONCEPT/MESURE/TEMPS/LATERALITE),
# 3 seeds each, then run eval_linking.py. Skips runs that already have results.
# Detached usage (survives logout):
#   GPUS="0 2" setsid nohup benchmark/run_linking.sh > benchmark/logs/run_linking.log 2>&1 < /dev/null &
set -u
cd "$(dirname "$0")"
read -r -a GPU_LIST <<< "${GPUS:-0 2}"

run_model() {  # $1 = model key, $2 = GPU
  local model="$1" gpu="$2"
  for s in 1 2 3; do
    if [ -f "results/linking/${model}_deft2021_seed${s}.json" ]; then
      echo "$(date +%T) [$model] skip seed $s (done)"; continue
    fi
    echo "$(date +%T) [$model] start seed $s on GPU $gpu"
    if CUDA_VISIBLE_DEVICES="$gpu" ../.venv/bin/python -u train_supervised.py --schema linking --model "$model" \
        --benchmark deft2021 --seed "$s" > "logs/linking_${model}_${s}.log" 2>&1; then
      echo "$(date +%T) [$model] $(tail -1 "logs/linking_${model}_${s}.log")"
    else
      echo "$(date +%T) [$model] FAILED seed $s (see logs/linking_${model}_${s}.log)"
    fi
  done
}

# Two GPUs: camembert-bio + doctobert in parallel, then transbert.
run_model camembert-bio "${GPU_LIST[0]}" &
run_model doctobert "${GPU_LIST[1]:-${GPU_LIST[0]}}" &
wait
run_model transbert "${GPU_LIST[0]}"

CUDA_VISIBLE_DEVICES="${GPU_LIST[0]}" ../.venv/bin/python -u eval_linking.py > logs/eval_linking.log 2>&1 \
  && echo "$(date +%T) eval done" || echo "$(date +%T) eval FAILED (see logs/eval_linking.log)"
echo "$(date +%T) ALL DONE -> results/linking/LINKING_SUMMARY.md"
