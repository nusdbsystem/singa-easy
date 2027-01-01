#!/usr/bin/env bash
# Run every experiment of docs/reproduce.md. Every GPU works on one job at a time, and the jobs do not depend on the
# number of GPUs. Finished jobs are skipped, so the script can be started again after an interruption.
#
#   GPUS="0 1" experiments/run_all.sh                              everything
#   ONLY="train_xray|serve_xray" experiments/run_all.sh            the jobs that match a regular expression
set -u
cd "$(dirname "$0")/.."
PY=${PY:-env/bin/python}; GPUS=${GPUS:-0}; SEED=${SEED:-0}
R=experiments/results; LOGS=$R/logs; mkdir -p "$LOGS"

# sizes of the requests, in mini-batches
PAPER="1 5 10 20 30 40 50 60 70 80 100 120 140 150 160 170 180 200 250 300 350 400 450 550 600 650 700 750 800 1000 1200 1400 1600 1800 2000"
PRETRAINED="100 200 300 350 400 450 500 550 600 650 700 750 800 900 1000 1100 1200 1400 1600"
WIDE="50 100 150 175 200 225 250 275 300 350 400 450 500 550 600 700 800 900 1000 1200"        # of 64 images each

# name | job that has to be finished before | command
jobs_list() { cat <<J
train_xray_paper||-m src.train --dataset xray --seed $SEED --out $R/xray_paper
serve_xray_paper|train_xray_paper|-m src.serve --run $R/xray_paper --out $R/serving_xray_paper --loads $PAPER
train_xray_pretrained||-m src.train --dataset xray --seed $SEED --pretrained --lr 0.01 --epochs 100 --out $R/xray_pretrained
serve_xray_pretrained|train_xray_pretrained|-m src.serve --run $R/xray_pretrained --out $R/serving_xray_pretrained --no-forward --loads $PRETRAINED
train_xray_wide||-m src.train --dataset xray --seed $SEED --pretrained --lr 0.01 --epochs 100 --rates 1 0.5 0.25 0.125 --out $R/xray_wide
serve_xray_wide|train_xray_wide|-m src.serve --run $R/xray_wide --out $R/serving_xray_wide --batch 64 --no-forward --loads $WIDE
train_cifar10||-m src.train --dataset cifar10 --seed $SEED --out $R/cifar10
serve_cifar10|train_cifar10|-m src.serve --run $R/cifar10 --out $R/serving_cifar10 --loads 100 300
speed_cifar10|train_cifar10|experiments/measure_speed.py cifar10
speed_xray||experiments/measure_speed.py xray
serve_baselines|serve_xray_wide|experiments/baselines.py --run $R/xray_wide --serving $R/serving_xray_wide
scale_training||experiments/scalability_training.py --workers 1 2 4 8 16
J
}

run_job() {   # run_job <name> <GPU> <slot> <command>
  local name=$1 gpu=$2 slot=$3 rc; shift 3
  echo "$(date -u +%FT%TZ) start $name on GPU $gpu"
  case $name in
    serve_*|speed_*|scale_*) export MAX_LOAD=${SERVE_MAX_LOAD:-8} ;;      # times are measured on a calm machine only
    *) unset MAX_LOAD ;;
  esac
  [ "$name" = scale_training ] && export CORES=16 || unset CORES
  GPU=$gpu SLOT=$slot USAGE_LOG=$LOGS/$name.usage scripts/limited.sh "$PY" "$@" > "$LOGS/$name.out" 2>&1; rc=$?
  echo "$(date -u +%FT%TZ) end $name rc=$rc"
  case $rc in
    0) touch "$LOGS/$name.done" ;;
    75) tail -1 "$LOGS/$name.out"; sleep 300 ;;                   # the machine is busy, try again later
    *) touch "$LOGS/$name.failed" ;;
  esac
  rm -f "$LOGS/$name.running"
}

worker() {   # worker <GPU> <slot>: take jobs until none is left; every slot has its own CPU cores
  local name need command waiting started
  while :; do
    waiting=0 started=0
    while IFS='|' read -r name need command <&3; do
      if [ -e "$LOGS/$name.done" ] || [ -e "$LOGS/$name.failed" ]; then continue; fi
      if [ -n "$need" ] && [ -e "$LOGS/$need.failed" ]; then touch "$LOGS/$name.failed"; continue; fi
      waiting=1
      if [ -n "$need" ] && [ ! -e "$LOGS/$need.done" ]; then continue; fi
      ( set -C; echo "GPU $1" > "$LOGS/$name.running" ) 2>/dev/null || continue       # another GPU has this job
      run_job "$name" "$1" "$2" $command
      started=1; break
    done 3< <(jobs_list | grep -E "^(${ONLY:-.*})")
    [ $waiting = 0 ] && break
    [ $started = 0 ] && sleep 30
  done
}

slot=${FIRST_SLOT:-0}
for gpu in $GPUS; do worker "$gpu" "$slot" & slot=$((slot + 1)); done
wait

# serving on one and on several GPUs, when all GPUs are free again
set -- $GPUS
if [ $# -gt 1 ] && [ -e "$LOGS/serve_xray_wide.done" ] && [ ! -e "$LOGS/scale_serving.done" ] && echo scale_serving | grep -qE "^(${ONLY:-.*})"; then
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$(IFS=,; echo "$*") nice -n 19 "$PY" experiments/scalability_serving.py \
    --run $R/xray_wide --serving $R/serving_xray_wide --gpus $(seq $#) > "$LOGS/scale_serving.out" 2>&1 && touch "$LOGS/scale_serving.done"
fi
echo "$(date -u +%FT%TZ) finished"
if ls "$LOGS"/*.failed 2>/dev/null; then exit 1; fi
