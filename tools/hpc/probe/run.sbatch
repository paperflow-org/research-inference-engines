#!/bin/bash
# GPU job: every workload of one program on one L40S, one process each. ENGINE and LOADS are set at submit time.
# Optional: MAX_LEN (common length limit, results go to <engine>-len<N>), MAXTRIES, ATTEMPTS ("3 4").
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}" "${ENGINE:?}" "${LOADS:?}"
# Compute nodes set a Squid proxy that answers requests to 127.0.0.1 with 403; everything here is local.
unset http_proxy https_proxy ftp_proxy all_proxy HTTP_PROXY HTTPS_PROXY FTP_PROXY ALL_PROXY
export OUT="$WORK/probe-out/$ENGINE${MAX_LEN:+-len$MAX_LEN}"; mkdir -p "$OUT" "$WORK/homes/$ENGINE"
UUID=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES=$UUID
nvidia-smi -i "$UUID" --query-gpu=name,memory.total,memory.used,driver_version --format=csv,noheader | tee "$OUT/gpu.txt"

declare -A TRIES=( [vllm]=3 [sglang]=3 [trtllm]=3 [lmdeploy]=3 [max]=3 [vllm-omni]=2 [diffusers]=2 [faster-whisper]=1 )
case $ENGINE in
  vllm|sglang|trtllm|lmdeploy|max|vllm-omni)
    SIF="$WORK/sif/$ENGINE.sif"
    IN=(apptainer exec --nv --cleanenv --home "$WORK/homes/$ENGINE" -B "$WORK" --pwd "$PWD"
        --env "WORK=$WORK,OUT=$OUT,ENGINE=$ENGINE,HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=$UUID,MAX_LEN=${MAX_LEN:-}")
    # MAX writes into /opt/venv (Mojo cache, modular.cfg); --writable-tmpfs is too small for that, so the
    # overlay lives on the node's disk. Qwen3 text models also need the max-contrib package (max-contrib.sbatch).
    if [ "$ENGINE" = max ]; then
      overlay="/tmp/$USER-max-$SLURM_JOB_ID"; mkdir -p "$overlay"
      trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT
      IN+=(--overlay "$overlay" --env "PYTHONPATH=$WORK/max-contrib,MODULAR_TELEMETRY_ENABLED=false,MAX_SERVE_DISABLE_TELEMETRY=1")
    fi
    run_py() { RESULT=$1; shift; "${IN[@]}" --env "RESULT=$RESULT" "$SIF" python3 "$@"; }
    "${IN[@]}" "$SIF" sh -c 'python3 -V; python3 -c "import torch; print(\"torch\", torch.__version__, torch.version.cuda)" 2>/dev/null; pip list 2>/dev/null | grep -iE "^(vllm|vllm-omni|sglang|tensorrt.llm|lmdeploy|max|modular|transformers|diffusers) " ' | tee "$OUT/versions.txt" ;;
  diffusers|faster-whisper)
    module load python/3.13.5; source "$WORK/venvs/$ENGINE/bin/activate"
    export HF_HUB_OFFLINE=1
    if [ "$ENGINE" = faster-whisper ]; then
      export LD_LIBRARY_PATH=$(python -c 'import glob,sysconfig; print(":".join(glob.glob(sysconfig.get_paths()["purelib"]+"/nvidia/*/lib")))'):${LD_LIBRARY_PATH:-}
    fi
    run_py() { local r=$1; shift; RESULT=$r python "$@"; }
    pip freeze | grep -iE "^(torch|diffusers|transformers|faster-whisper|ctranslate2)=" | tee "$OUT/versions.txt" ;;
esac
script=run_${ENGINE//-/}.py; [ "$ENGINE" = vllm-omni ] && script=run_omni.py

n=${TRIES[$ENGINE]}; [ -n "${MAXTRIES:-}" ] && ((MAXTRIES < n)) && n=$MAXTRIES
for load in $LOADS; do
  # ATTEMPTS runs exactly those configurations, whether or not an earlier one worked
  for a in ${ATTEMPTS:-$(seq 0 $((n - 1)))}; do
    res="$OUT/$load-a$a.json"; log="$OUT/$load-a$a.log"; mem="$OUT/$load-a$a.mem"
    [ -s "$res" ] && grep -q '"ok": true' "$res" && break
    # a failure is repeated only once the program's script has changed since
    [ -s "$res" ] && [ "$res" -nt "$script" ] && continue
    rm -f "$res"
    nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits -lms 500 > "$mem" & sampler=$!
    start=$(date +%s)
    run_py "$res" "$script" "$load" "$a" > "$log" 2>&1 < /dev/null &
    pid=$!
    ( sleep 600; kill -TERM $pid 2>/dev/null; sleep 20; kill -KILL $pid 2>/dev/null ) & dog=$!
    wait $pid; rc=$?
    pkill -P $dog 2>/dev/null; kill $dog 2>/dev/null
    kill $sampler; wait $sampler 2>/dev/null
    # anything the program left on the card belongs to this job
    for p in $(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader); do kill -9 "$p" 2>/dev/null; done
    sleep 5
    [ -s "$res" ] || echo "{\"ok\": false, \"error\": \"no result, exit $rc\"}" > "$res"
    echo "== $ENGINE $load attempt $a: rc=$rc $(( $(date +%s) - start ))s peak_MiB=$(sort -n "$mem" | tail -1) $(cut -c1-300 "$res")"
    grep -q '"ok": true' "$res" && { [ -n "${ATTEMPTS:-}" ] || break; continue; }
    grep -iE 'error|exception|out of memory|not supported|no kernel' "$log" | grep -v '^ *$' | tail -4 | cut -c1-240
  done
done
echo "done $(date -Is)"
