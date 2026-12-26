#!/bin/bash
# GPU job: every configuration of smoke.tsv (or $ROWS) for the programs in ENGINES, one process each. Resumable.
# Results go to $WORK/trial-out/<engine>/<workload>-c<i>.{json,log,mem}.
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}" "${ENGINES:?}"
ROWS=${ROWS:-smoke.tsv}
TIMEOUT=${TIMEOUT:-600}
# Compute nodes set a Squid proxy that answers requests to 127.0.0.1 with 403; everything here is local.
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
CODE=$(cd "$PWD/.." && pwd)
UUID=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=$UUID
overlay="/tmp/$USER-max-$SLURM_JOB_ID"
trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT

run_one() {  # engine workload index settings
  local engine=$1 load=$2 i=$3 settings=$4
  export OUT="$WORK/trial-out/$engine"; mkdir -p "$OUT" "$WORK/homes/$engine"
  local res="$OUT/$load-c$i.json" log="$OUT/$load-c$i.log" mem="$OUT/$load-c$i.mem"
  [ -s "$res" ] && grep -q '"ok": true' "$res" && return
  # a failure is repeated only once the trial script has changed since
  [ -s "$res" ] && [ "$res" -nt trial.py ] && return
  (( SECONDS > 2900 )) && { echo "SKIPPED (time) $engine $load c$i"; return; }
  rm -f "$res"
  local cmd
  case $engine in
    diffusers|faster-whisper)
      cmd=(bash -c 'module load python/3.13.5; source "$WORK/venvs/$ENGINE/bin/activate"
           [ "$ENGINE" = faster-whisper ] && export LD_LIBRARY_PATH=$(python -c "import glob,sysconfig; print(\":\".join(glob.glob(sysconfig.get_paths()[\"purelib\"]+\"/nvidia/*/lib\")))"):${LD_LIBRARY_PATH:-}
           HF_HUB_OFFLINE=1 python trial.py "$0"' "$load")
      export WORK ENGINE=$engine SETTINGS=$settings RESULT=$res ;;
    *)
      cmd=(apptainer exec --nv --cleanenv --home "$WORK/homes/$engine" -B "$WORK" -B "$CODE" --pwd "$PWD"
           --env "HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=$UUID"
           --env "WORK=$WORK,OUT=$OUT,ENGINE=$engine,RESULT=$res")
      # --env splits values at commas and chokes on quotes, so the JSON goes through the environment
      export APPTAINERENV_SETTINGS=$settings
      if [ "$engine" = max ]; then
        mkdir -p "$overlay"
        cmd+=(--overlay "$overlay" --env "PYTHONPATH=$WORK/max-contrib,MODULAR_TELEMETRY_ENABLED=false,MAX_SERVE_DISABLE_TELEMETRY=1")
      fi
      cmd+=("$WORK/sif/$engine.sif" python3 trial.py "$load") ;;
  esac
  nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" & local sampler=$!
  local start=$(date +%s)
  "${cmd[@]}" > "$log" 2>&1 < /dev/null & local pid=$!
  ( sleep $TIMEOUT; kill -TERM $pid 2>/dev/null; sleep 20; kill -KILL $pid 2>/dev/null ) & local dog=$!
  wait $pid; local rc=$?
  pkill -P $dog 2>/dev/null; kill $dog 2>/dev/null
  kill $sampler; wait $sampler 2>/dev/null
  # anything the program left on the card belongs to this job
  for p in $(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  [ -s "$res" ] || echo "{\"ok\": false, \"error\": \"no result, exit $rc\"}" > "$res"
  echo "== $engine $load c$i $settings rc=$rc $(( $(date +%s) - start ))s peak_MiB=$(sort -n "$mem" | tail -1) $(cut -c1-260 "$res")"
}

for engine in $ENGINES; do
  while IFS=$'\t' read -r e load i settings <&3; do
    [ "$e" = "$engine" ] && run_one "$e" "$load" "$i" "$settings"
  done 3< "$ROWS"
done
echo "done $(date -Is)"
