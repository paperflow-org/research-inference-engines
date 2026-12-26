#!/bin/bash
# CPU job: the max[contrib] package, which the official MAX image leaves out and Qwen text models need.
set -euo pipefail
: "${WORK:?}"
module load python/3.13.5
"$WORK/venvs/tools/bin/pip" install -q --no-deps --upgrade --target "$WORK/max-contrib" max-contrib==26.8.0
find "$WORK/max-contrib" -maxdepth 3 -not -path '*__pycache__*' | head -30
