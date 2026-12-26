#!/bin/bash
# GPU job: SGLang speech with batching settings, then every text and image-understanding program at the
# common length limit.
#SBATCH -p sharing
#SBATCH --gres=gpu:l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:59:00
set -uo pipefail
: "${WORK:?}"
ENGINE=sglang LOADS=asr ATTEMPTS="3 4" bash run.sbatch
for engine in vllm sglang trtllm lmdeploy max; do
  ENGINE=$engine LOADS="text vlm" MAXTRIES=1 MAX_LEN=4096 bash run.sbatch
done
