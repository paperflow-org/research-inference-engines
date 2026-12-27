#!/bin/bash
# GPU job: one round of one workload (rules/measurement.yaml, definition round): every program at its default
# and its tuned configuration, in the order of plan.tsv, each in a fresh process. Run from tools/hpc/round with
# WORK, LOAD and ROUND set. A round that does not fit is continued by submitting the job again on the same node.
# Optional: CODE (commit of these scripts). Results: $WORK/rounds/results/<workload>__r<N>__<engine>__<config>.*
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}" "${LOAD:?}" "${ROUND:?}"
CODE=${CODE:-unknown}
WALL=3540 LIMIT=2400 SCORING=240
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
module load python/3.13.5
# every input is handed over at once, and a server takes one connection for each
ulimit -n "$(ulimit -Hn)"
TRIAL_DIR=$(cd ../trial && pwd) CODE_DIR=$(cd .. && pwd)
T="$WORK/rounds"; R="$T/results"; INPUT_SET="$WORK/inputs/measured"
key="${LOAD}__r$ROUND"
mkdir -p "$R" "$T/versions" "$T/nodes" "$T/claims"

UUID=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=$UUID
used=$(nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits)
export DRIVER=$(nvidia-smi -i "$UUID" --query-gpu=driver_version --format=csv,noheader)
echo "node $(hostname) job $SLURM_JOB_ID $key gpu_used_MiB $used driver $DRIVER open_files $(ulimit -n)"
(( used < 1000 )) || { echo "the card is not free, leaving the round to another job"; exit 1; }
(( ${DRIVER%%.*} >= 580 )) || { echo "the driver is too old for the programs, leaving the round to another job"; exit 1; }
node=$(cat "$T/nodes/$key" 2>/dev/null)
[ -z "$node" ] || [ "$node" = "$(hostname)" ] || { echo "$key runs on $node, not here"; exit 1; }
if ! mkdir "$T/claims/$key" 2>/dev/null; then
  owner=$(cat "$T/claims/$key/owner" 2>/dev/null)
  [ -n "$owner" ] && [ "$owner" != "$SLURM_JOB_ID" ] && [ -n "$(squeue -h -j "$owner" -t RUNNING -o %i 2>/dev/null)" ] \
    && { echo "job $owner is running $key"; exit 1; }
fi
echo "$SLURM_JOB_ID" > "$T/claims/$key/owner"
overlay="/tmp/$USER-max-$SLURM_JOB_ID"
trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT
source "$TRIAL_DIR/launch.sh"

# plan.tsv: workload, round, engine, config, seconds it needs, the tuning trial of the configuration, settings
mapfile -t rows < <(awk -F'\t' -v l="$LOAD" -v r="$ROUND" '$1 == l && $2 == r' plan.tsv)
ran=0 order=0
for row in "${rows[@]}"; do
  order=$((order + 1))
  IFS=$'\t' read -r load round engine config need trial settings <<< "$row"
  id="${key}__${engine}__${config}"
  res="$R/$id.json"; log="$R/$id.log"; mem="$R/$id.mem"
  [ -s "$res" ] && continue
  # the order is part of the round, so nothing is skipped ahead: the next job takes it up from here
  left=$(( WALL - SECONDS - SCORING ))
  (( left < need )) && break
  limit=$(( left < LIMIT ? left : LIMIT ))
  echo "$(hostname)" > "$T/nodes/$key"
  versions "$engine"
  trial_cmd "$engine" "$load" "$settings" "$res"
  nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" & sampler=$!
  start=$(date +%s)
  timeout -k 20 "$limit" "${cmd[@]}" > "$log" 2>&1 < /dev/null; rc=$?
  took=$(( $(date +%s) - start ))
  kill $sampler; wait $sampler 2>/dev/null
  for p in $(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  timedout=$(( (rc == 124 || rc == 137) && took >= limit ))
  if [ ! -s "$res" ] && (( timedout && limit < LIMIT )); then
    echo "== $id cut by the end of the job after ${took}s, not counted"; break
  fi
  if grep -q '^FATAL:' "$log"; then
    echo "== $id container did not start, not counted: $(grep -m1 '^FATAL:' "$log" | cut -c1-200)"; rm -f "$res"; break
  fi
  if [ ! -s "$res" ]; then
    why="no result, exit $rc"; (( timedout )) && why="time limit of ${LIMIT}s"
    echo "{\"ok\": false, \"error\": \"$why\"}" > "$res"
  fi
  peak=$(sort -n "$mem" | tail -1)
  EXTRA="{\"round\": $round, \"config\": \"$config\", \"order\": $order}" \
    python3 "$CODE_DIR/tune/record.py" "$res" "$engine" "$load" "$trial" "$settings" "$took" "${peak:-0}" "$SLURM_JOB_ID" "$(hostname)" "$CODE" "$T/versions/$engine.txt"
  ran=$((ran + 1))
done

(source "$WORK/venvs/diffusers/bin/activate"; HF_HUB_OFFLINE=1 timeout -k 20 $(( WALL - SECONDS > 60 ? WALL - SECONDS : 60 )) python "$CODE_DIR/tune/score.py" "$WORK" measured "$R")

open=0
for row in "${rows[@]}"; do
  IFS=$'\t' read -r load round engine config need trial settings <<< "$row"
  [ -s "$R/${key}__${engine}__${config}.json" ] || open=$((open + 1))
done
echo "ran $ran, open $open, $(date -Is)"
