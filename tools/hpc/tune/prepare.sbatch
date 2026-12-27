#!/bin/bash
# CPU job: LibriSpeech dev-clean, the CLIP model and the tuning inputs. Run from tools/hpc/tune.
# PARTS limits the inputs that are rebuilt, for example PARTS=asr. MEASURED=1 builds the measured inputs of the
# timed rounds instead, from LibriSpeech test-clean (fetched by probe/fetch.sbatch).
#SBATCH -p sharing
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 00:59:00
set -euo pipefail
HERE=$PWD
: "${WORK:?}"
module load python/3.13.5
export HF_HOME="$WORK/hf" PIP_CACHE_DIR="$WORK/pip-cache"
[ -x "$WORK/venvs/prep/bin/python" ] || python -m venv "$WORK/venvs/prep"
source "$WORK/venvs/prep/bin/activate"
pip install -q --upgrade pip
pip install -q huggingface_hub pyarrow pillow soundfile numpy transformers jinja2
cd "$WORK/data"
if [ ! -d LibriSpeech/dev-clean ]; then
  for host in www.openslr.org openslr.elda.org openslr.trmal.net openslr.magicdatatech.com; do
    curl -fsSL --retry 3 -C - -o dev-clean.tar.gz "https://$host/resources/12/dev-clean.tar.gz" && break
  done
  echo "42e2234ba48799c1f50f24a7926300a1  dev-clean.tar.gz" | md5sum -c -
  tar -xzf dev-clean.tar.gz
fi
hf download openai/clip-vit-large-patch14 --revision 32bd64288804d66eefd0ccbe215aa642df71cc41 \
  --include '*.json' --include '*.txt' --include model.safetensors --local-dir "$WORK/models/clip-vit-large-patch14" >/dev/null
cd "$HERE"
python prepare.py "$WORK" ${MEASURED:+--measured} ${PARTS:-}
pip freeze > "$WORK/venvs/prep.freeze.txt"
