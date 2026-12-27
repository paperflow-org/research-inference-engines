# Sourced by the job scripts: how each program's trial process is started. The caller sets WORK, R (results
# folder), T (where versions/ lives), INPUT_SET, TRIAL_DIR, CODE_DIR, UUID and overlay.

trial_cmd() {  # engine workload settings result -> fills cmd
  local engine=$1 load=$2 settings=$3 res=$4
  case $engine in
    diffusers|faster-whisper)
      export WORK INPUTS="$INPUT_SET" WARMUP=16 OUT="$R" ENGINE=$engine SETTINGS=$settings RESULT=$res
      cmd=(bash -c 'module load python/3.13.5; source "$WORK/venvs/$ENGINE/bin/activate"
           [ "$ENGINE" = faster-whisper ] && export LD_LIBRARY_PATH=$(python -c "import glob,sysconfig; print(\":\".join(glob.glob(sysconfig.get_paths()[\"purelib\"]+\"/nvidia/*/lib\")))"):${LD_LIBRARY_PATH:-}
           HF_HUB_OFFLINE=1 python "$0" "$1"' "$TRIAL_DIR/trial.py" "$load") ;;
    *)
      mkdir -p "$WORK/homes/$engine"
      # --env splits values at commas and chokes on quotes, so the JSON goes through the environment
      export APPTAINERENV_SETTINGS=$settings
      cmd=(apptainer exec --nv --cleanenv --home "$WORK/homes/$engine" -B "$WORK" -B "$CODE_DIR" --pwd "$TRIAL_DIR"
           --env "HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1,CUDA_VISIBLE_DEVICES=$UUID"
           --env "WORK=$WORK,OUT=$R,ENGINE=$engine,RESULT=$res,INPUTS=$INPUT_SET,WARMUP=16")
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
