#!/bin/bash
# GPU job: all programs in turn on one L40S. First pass tries each default configuration, second pass the fallbacks.
# Finished units are skipped, so the same job can be submitted again after the time limit.
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}"
for tries in 1 3; do
  for spec in "vllm:text asr vlm" "trtllm:text asr image vlm" "sglang:text asr image vlm" "lmdeploy:text vlm" \
              "max:text image vlm" "faster-whisper:asr" "diffusers:image" "vllm-omni:image"; do
    engine=${spec%%:*}
    case $engine in faster-whisper|diffusers) ;; *) [ -s "$WORK/sif/$engine.sif" ] || { echo "no image yet: $engine"; continue; } ;; esac
    ENGINE=$engine LOADS=${spec#*:} MAXTRIES=$tries bash run.sbatch
  done
done
