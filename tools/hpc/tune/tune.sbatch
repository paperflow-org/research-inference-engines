#!/bin/bash
# GPU job: the tuning trials of plan.tsv, one process each, until the job's time runs out. Run from
# tools/hpc/tune with WORK set. A job does not submit anything: submit it again while trials are open.
# Optional: MAXTRIAL (run only trials up to this number), ENGINES, SKIP (engine:workload or *:workload
# pairs to leave out), CODE (commit of these scripts), and for checks outside the study PLAN and TUNE_DIR.
# Results: $WORK/tune/results/<engine>__<workload>__tNN.{json,score.json,log,mem}.
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}"
MAXTRIAL=${MAXTRIAL:-99} ENGINES=${ENGINES:-} SKIP=${SKIP:-} CODE=${CODE:-unknown} PLAN=${PLAN:-plan.tsv}
WALL=3540 LIMIT=1800 SCORING=300   # job length, trial_time_limit_minutes, time kept for scoring
# Compute nodes set a Squid proxy that answers requests to 127.0.0.1 with 403; everything here is local.
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
module load python/3.13.5
TRIAL_DIR=$(cd ../trial && pwd) CODE_DIR=$(cd .. && pwd)
T=${TUNE_DIR:-$WORK/tune}; R="$T/results"; C="$T/claims"
mkdir -p "$R" "$C" "$T/versions"

UUID=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=$UUID
used=$(nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits)
export DRIVER=$(nvidia-smi -i "$UUID" --query-gpu=driver_version --format=csv,noheader)
echo "node $(hostname) job $SLURM_JOB_ID gpu_used_MiB $used driver $DRIVER"
# most of the images need CUDA 13; a node with an older driver (d4051 has CUDA 12.8) cannot start them
(( ${DRIVER%%.*} >= 580 )) || { echo "the driver is too old for the programs, leaving the trials to another job"; exit 1; }
(( used < 1000 )) || { echo "the card is not free, leaving the trials to another job"; exit 1; }
overlay="/tmp/$USER-max-$SLURM_JOB_ID"
trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT

trial_cmd() {  # engine workload settings result -> fills cmd
  local engine=$1 load=$2 settings=$3 res=$4
  case $engine in
    diffusers|faster-whisper)
      export WORK INPUTS="$WORK/inputs/tuning" WARMUP=16 OUT="$R" ENGINE=$engine SETTINGS=$settings RESULT=$res
      cmd=(bash -c 'module load python/3.13.5; source "$WORK/venvs/$ENGINE/bin/activate"
           [ "$ENGINE" = faster-whisper ] && export LD_LIBRARY_PATH=$(python -c "import glob,sysconfig; print(\":\".join(glob.glob(sysconfig.get_paths()[\"purelib\"]+\"/nvidia/*/lib\")))"):${LD_LIBRARY_PATH:-}
           HF_HUB_OFFLINE=1 python "$0" "$1"' "$TRIAL_DIR/trial.py" "$load") ;;
    *)
      mkdir -p "$WORK/homes/$engine"
      # --env splits values at commas and chokes on quotes, so the JSON goes through the environment
      export APPTAINERENV_SETTINGS=$settings
      cmd=(apptainer exec --nv --cleanenv --home "$WORK/homes/$engine" -B "$WORK" -B "$CODE_DIR" --pwd "$TRIAL_DIR"
           --env "HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=$UUID"
           --env "WORK=$WORK,OUT=$R,ENGINE=$engine,RESULT=$res,INPUTS=$WORK/inputs/tuning,WARMUP=16")
      if [ "$engine" = max ]; then
        mkdir -p "$overlay"
        cmd+=(--overlay "$overlay" --env "PYTHONPATH=$WORK/max-contrib,MODULAR_TELEMETRY_ENABLED=false,MAX_SERVE_DISABLE_TELEMETRY=1")
      fi
      cmd+=("$WORK/sif/$engine.sif" python3 trial.py "$load") ;;
  esac
}

versions() {  # engine
  local f="$T/versions/$1.txt"; [ -s "$f" ] && return
  case $1 in
    diffusers|faster-whisper)
      "$WORK/venvs/$1/bin/pip" freeze | grep -iE "^(torch|diffusers|transformers|faster-whisper|ctranslate2)=" > "$f" ;;
    *)
      apptainer exec --cleanenv "$WORK/sif/$1.sif" sh -c \
        'pip list 2>/dev/null | grep -iE "^(vllm|vllm-omni|sglang|tensorrt.llm|lmdeploy|max|modular|torch|transformers|diffusers) "' > "$f" ;;
  esac
}

claim() {  # id -> true if this job now owns it
  local d="$C/$1" owner
  if ! mkdir "$d" 2>/dev/null; then
    owner=$(cat "$d/owner" 2>/dev/null)
    [ -n "$owner" ] && [ "$owner" != "$SLURM_JOB_ID" ] && [ -n "$(squeue -h -j "$owner" -t RUNNING -o %i 2>/dev/null)" ] && return 1
  fi
  echo "$SLURM_JOB_ID" > "$d/owner"
}

wanted() {  # engine workload trial
  (( $3 <= MAXTRIAL )) && { [ -z "$ENGINES" ] || [[ " $ENGINES " == *" $1 "* ]]; } \
    && [[ " $SKIP " != *" $1:$2 "* && " $SKIP " != *" *:$2 "* ]]
}

# the plan is read once: a file replaced on the shared file system while the job runs cannot end the loop
mapfile -t rows < "$PLAN"
ran=0
for row in "${rows[@]}"; do
  IFS=$'\t' read -r engine load n settings <<< "$row"
  wanted "$engine" "$load" "$n" || continue
  id=$(printf '%s__%s__t%02d' "$engine" "$load" "$n")
  res="$R/$id.json"; log="$R/$id.log"; mem="$R/$id.mem"
  [ -s "$res" ] && continue
  left=$(( WALL - SECONDS - SCORING ))
  (( left < 420 )) && break
  limit=$(( left < LIMIT ? left : LIMIT ))
  claim "$id" || continue
  versions "$engine"
  trial_cmd "$engine" "$load" "$settings" "$res"
  nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" & sampler=$!
  start=$(date +%s)
  timeout -k 20 "$limit" "${cmd[@]}" > "$log" 2>&1 < /dev/null; rc=$?
  took=$(( $(date +%s) - start ))
  kill $sampler; wait $sampler 2>/dev/null
  # anything the program left on the card belongs to this job
  for p in $(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
  sleep 5
  # a program that kills itself exits with 137 too, so only one that used up its time has timed out
  timedout=$(( (rc == 124 || rc == 137) && took >= limit ))
  if [ ! -s "$res" ] && (( timedout && limit < LIMIT )); then
    echo "== $id cut by the end of the job after ${took}s, not counted"; rm -rf "$C/$id"; break
  fi
  if grep -q '^FATAL:' "$log"; then
    echo "== $id container did not start, not counted: $(grep -m1 '^FATAL:' "$log" | cut -c1-200)"; rm -rf "$res" "$C/$id"; continue
  fi
  if [ ! -s "$res" ]; then
    why="no result, exit $rc"; (( timedout )) && why="time limit of ${LIMIT}s"
    echo "{\"ok\": false, \"error\": \"$why\"}" > "$res"
  fi
  peak=$(sort -n "$mem" | tail -1)
  python3 record.py "$res" "$engine" "$load" "$n" "$settings" "$took" "${peak:-0}" "$SLURM_JOB_ID" "$(hostname)" "$CODE" "$T/versions/$engine.txt"
  ran=$((ran + 1))
done

(source "$WORK/venvs/diffusers/bin/activate"; HF_HUB_OFFLINE=1 timeout -k 20 $(( WALL - SECONDS > 60 ? WALL - SECONDS : 60 )) python score.py "$WORK")

open=0
for row in "${rows[@]}"; do
  IFS=$'\t' read -r engine load n settings <<< "$row"
  wanted "$engine" "$load" "$n" && [ ! -s "$(printf '%s/%s__%s__t%02d.json' "$R" "$engine" "$load" "$n")" ] && open=$((open + 1))
done
echo "ran $ran, open $open, $(date -Is)"
