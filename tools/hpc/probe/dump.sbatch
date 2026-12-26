#!/bin/bash
# CPU job: the settings each installed program accepts, one file per program under $WORK/settings.
#SBATCH -p sharing
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 00:45:00
set -uo pipefail
: "${WORK:?}"
OUT="$WORK/settings"; mkdir -p "$OUT" "$WORK/homes/dump"
in_image() {
  local engine=$1; shift
  apptainer exec --cleanenv --home "$WORK/homes/dump" -B "$WORK" --pwd "$PWD" \
    --env "HF_HUB_OFFLINE=1,PYTHONNOUSERSITE=1" "$WORK/sif/$engine.sif" "$@"
}
dump() {
  local engine=$1; shift
  echo "== $engine"; in_image "$engine" python3 dump_settings.py "$@" > "$OUT/$engine.txt" 2> "$OUT/$engine.err"
}
dump vllm vllm.engine.arg_utils:EngineArgs
dump sglang sglang.srt.server_args:ServerArgs sglang.multimodal_gen.runtime.server_args.server_args:ServerArgs
dump trtllm tensorrt_llm.llmapi.llm_args:TorchLlmArgs tensorrt_llm.llmapi:KvCacheConfig tensorrt_llm.llmapi:SchedulerConfig \
  tensorrt_llm.llmapi.llm_args:TorchCompileConfig tensorrt_llm.visual_gen.args:VisualGenArgs tensorrt_llm.visual_gen.args:AttentionConfig \
  tensorrt_llm.visual_gen.args:TorchCompileConfig tensorrt_llm.visual_gen.args:CompilationConfig tensorrt_llm.visual_gen.args:ParallelConfig
dump lmdeploy lmdeploy:PytorchEngineConfig lmdeploy:TurbomindEngineConfig
dump vllm-omni vllm_omni.diffusion.data:OmniDiffusionConfig vllm_omni.entrypoints.omni:Omni
# MAX writes a Mojo cache into its own install, so it needs a writable overlay even for --help
overlay="/tmp/$USER-dump-$SLURM_JOB_ID"; mkdir -p "$overlay"
trap 'chmod -R u+rwX "$overlay" 2>/dev/null; rm -rf "$overlay"' EXIT
echo "== max"; apptainer exec --cleanenv --overlay "$overlay" --home "$WORK/homes/dump" -B "$WORK" "$WORK/sif/max.sif" \
  max serve --help > "$OUT/max.txt" 2> "$OUT/max.err"

module load python/3.13.5
( source "$WORK/venvs/diffusers/bin/activate"
  python dump_settings.py diffusers:Flux2KleinPipeline.__call__ diffusers.models.attention_dispatch:AttentionBackendName > "$OUT/diffusers.txt" 2> "$OUT/diffusers.err"
  python -c 'from diffusers.models.attention_dispatch import AttentionBackendName as B; print("backends:", [b.value for b in B])' >> "$OUT/diffusers.txt" 2>> "$OUT/diffusers.err"
  pip list 2>/dev/null | grep -iE "flash.attn|xformers|^torch " >> "$OUT/diffusers.txt" )
( source "$WORK/venvs/faster-whisper/bin/activate"
  python dump_settings.py faster_whisper:WhisperModel faster_whisper:WhisperModel.transcribe \
    faster_whisper:BatchedInferencePipeline.transcribe > "$OUT/faster-whisper.txt" 2> "$OUT/faster-whisper.err" )
wc -l "$OUT"/*.txt
grep -H FAILED "$OUT"/*.txt || true
echo "done $(date -Is)"
