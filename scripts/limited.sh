#!/usr/bin/env bash
# Run one command with a small, fixed share of the machine.
#   scripts/limited.sh <command> [args...]
# Defaults can be changed with the environment variables below.
set -u
CORES=${CORES:-8}              # CPU cores the job may use
MEM_GB=${MEM_GB:-24}           # stop the job above this much memory (all its processes)
MIN_FREE_GB=${MIN_FREE_GB:-24} # do not start, or stop, when the machine has less available memory
MAX_LOAD=${MAX_LOAD:-36}       # do not start when the 1-minute load is above this
MIN_DISK_GB=${MIN_DISK_GB:-30} # do not start, or stop, when /home has less free space
GPU=${GPU:-}                   # GPU index; empty means no GPU
SLOT=${SLOT:-0}                 # jobs that run at the same time get different slots, so different CPU cores
USAGE_LOG=${USAGE_LOG:-}       # optional: file for the usage samples
# SHARE_GPU=1 allows a GPU that is already in use; only for training next to your own jobs, never for timing

avail_gb() { awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
disk_gb()  { df -BG --output=avail "$HOME" | tail -1 | tr -dc 0-9; }
load1()    { cut -d' ' -f1 /proc/loadavg; }

if awk "BEGIN{exit !($(load1) > $MAX_LOAD)}"; then echo "limited: load $(load1) > $MAX_LOAD, not started" >&2; exit 75; fi
if [ "$(avail_gb)" -lt $((MIN_FREE_GB + MEM_GB)) ]; then echo "limited: only $(avail_gb) GB memory available, not started" >&2; exit 75; fi
if [ "$(disk_gb)" -lt "$MIN_DISK_GB" ]; then echo "limited: only $(disk_gb) GB disk free, not started" >&2; exit 75; fi
if [ -n "$GPU" ]; then
  used=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits)
  if [ "$used" -gt 500 ] && [ "${SHARE_GPU:-0}" != 1 ]; then echo "limited: GPU $GPU is in use ($used MiB), not started" >&2; exit 75; fi
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
else
  export CUDA_VISIBLE_DEVICES=
fi
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4

n=$(nproc --all); cpus="$((n - CORES * (SLOT + 1)))-$((n - CORES * SLOT - 1))"
setsid nice -n 19 ionice -c 3 taskset -c "$cpus" "$@" &
pid=$!
stop() { kill -TERM -- "-$pid" 2>/dev/null; sleep 5; kill -KILL -- "-$pid" 2>/dev/null; }
trap 'stop; exit 130' INT TERM
(
  while kill -0 "$pid" 2>/dev/null; do
    # PSS counts memory shared between worker processes only once
    pss=$(for p in $(ps -o pid= -g "$pid" 2>/dev/null); do cat "/proc/$p/smaps_rollup" 2>/dev/null; done | awk '/^Pss:/{s+=$2} END{print int(s/1048576)}')
    free=$(avail_gb); disk=$(disk_gb)
    if [ -n "$USAGE_LOG" ]; then
      g=; [ -n "$GPU" ] && g=$(nvidia-smi -i "$GPU" --query-gpu=memory.used,utilization.gpu,temperature.gpu --format=csv,noheader,nounits)
      echo "$(date -u +%FT%TZ) job_mem_gb=$pss machine_avail_gb=$free disk_gb=$disk load=$(load1) gpu=[$g]" >> "$USAGE_LOG"
    fi
    if [ "$pss" -gt "$MEM_GB" ] || [ "$free" -lt "$MIN_FREE_GB" ] || [ "$disk" -lt "$MIN_DISK_GB" ]; then
      echo "limited: stopped (job ${pss} GB, machine ${free} GB available, disk ${disk} GB)" >&2; stop; break
    fi
    sleep 15
  done
) &
watch=$!
wait "$pid"; rc=$?
kill "$watch" 2>/dev/null
exit $rc
