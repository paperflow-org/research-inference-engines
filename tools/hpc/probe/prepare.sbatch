#!/bin/bash
set -euo pipefail
: "${WORK:?}"
module load python/3.13.5
source "$WORK/venvs/diffusers/bin/activate"
pip install -q soundfile
python prepare.py "$WORK"
