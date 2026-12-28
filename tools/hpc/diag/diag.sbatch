#!/bin/bash
# GPU job: run one program's default configuration on the measured inputs once for every value of CAPS, the
# most requests in flight (0: all at once). Run from tools/hpc/diag with WORK, ENGINE, LOAD and CAPS
# (space-separated) set. Diagnosis only, not data. Results: $WORK/diag/results
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}" "${ENGINE:?}" "${LOAD:?}" "${CAPS:?}"
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
module load python/3.13.5
ulimit -n "$(ulimit -Hn)"
TRIAL_DIR=$(cd ../trial && pwd) CODE_DIR=$(cd .. && pwd)
T="$WORK/diag"; R="$T/results"; INPUT_SET="$WORK/inputs/measured"
mkdir -p "$R"

UUID=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=$UUID
used=$(nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits)
DRIVER=$(nvidia-smi -i "$UUID" --query-gpu=driver_version --format=csv,noheader)
echo "node $(hostname) job $SLURM_JOB_ID $ENGINE $LOAD gpu_used_MiB $used driver $DRIVER"
(( used < 1000 && ${DRIVER%%.*} >= 580 )) || { echo "card busy or driver too old"; exit 1; }
overlay="/tmp/$USER-max-$SLURM_JOB_ID"
trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT
source "$TRIAL_DIR/launch.sh"

n=0
for cap in $CAPS; do
  n=$((n + 1))
  id="${ENGINE}__${LOAD}__$SLURM_JOB_ID-$n-cap$cap"
  res="$R/$id.json"; log="$R/$id.log"
  trial_cmd "$ENGINE" "$LOAD" '{}' "$res"
  cmd[${#cmd[@]}-2]="$CODE_DIR/diag/diag.py"
  export APPTAINERENV_CAP=$cap
  start=$(date +%s)
  timeout -k 20 1500 "${cmd[@]}" > "$log" 2>&1 < /dev/null; rc=$?
  took=$(( $(date +%s) - start ))
  for p in $(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  out=$(python3 -c 'import json,sys; r=json.load(open(sys.argv[1])); print("ok", r["run_s"], r["n"]) if r["ok"] else print("FAIL", r["error"][:120])' "$res" 2>/dev/null || echo "no result")
  echo "== cap $cap rc $rc took ${took}s: $out | $(grep -m1 '^LISTEN' "$log")"
done
echo "done $(date -Is)"
