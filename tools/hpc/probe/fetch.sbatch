#!/bin/bash
# CPU job: the four models at pinned revisions, LibriSpeech test-clean, and the two venvs that have no official image.
set -euo pipefail
: "${WORK:?}"
module load python/3.13.5
export HF_HOME="$WORK/hf" PIP_CACHE_DIR="$WORK/pip-cache"
venv() { [ -x "$WORK/venvs/$1/bin/python" ] || python -m venv "$WORK/venvs/$1"; source "$WORK/venvs/$1/bin/activate"; pip install -q --upgrade pip; }
venv tools; pip install -q huggingface_hub
while read -r repo rev; do hf download "$repo" --revision "$rev" --local-dir "$WORK/models/${repo##*/}" >/dev/null; echo "got $repo@$rev"; done < models.txt
deactivate
mkdir -p "$WORK/data"; cd "$WORK/data"
if [ ! -d LibriSpeech/test-clean ]; then
  # openslr.org sometimes answers 503; its mirrors serve the same file and the md5 below checks it.
  for host in www.openslr.org openslr.elda.org openslr.trmal.net openslr.magicdatatech.com; do
    curl -fsSL --retry 3 -C - -o test-clean.tar.gz "https://$host/resources/12/test-clean.tar.gz" && break
  done
  echo "32fa31d27d2e1cad72775fee3f4849a9  test-clean.tar.gz" | md5sum -c -
  tar -xzf test-clean.tar.gz
fi
venv diffusers
pip install -q torch --index-url https://download.pytorch.org/whl/cu128
pip install -q diffusers==0.43.0 transformers accelerate sentencepiece pillow
pip freeze > "$WORK/venvs/diffusers.freeze.txt"; deactivate
venv faster-whisper
pip install -q faster-whisper==1.2.1 nvidia-cublas-cu12 'nvidia-cudnn-cu12==9.*' soundfile
pip freeze > "$WORK/venvs/faster-whisper.freeze.txt"; deactivate
venv convert
pip install -q torch --index-url https://download.pytorch.org/whl/cpu
pip install -q ctranslate2 transformers
[ -s "$WORK/models/whisper-large-v3-turbo-ct2/model.bin" ] || ct2-transformers-converter --model "$WORK/models/whisper-large-v3-turbo" \
  --output_dir "$WORK/models/whisper-large-v3-turbo-ct2" --quantization float16 --copy_files tokenizer.json preprocessor_config.json --force
du -sh "$WORK"/models/* "$WORK"/venvs/*
