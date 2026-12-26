#!/bin/bash
# CPU job: build Apptainer images. NAMES lists entries of images.txt, separated by spaces.
set -euo pipefail
: "${NAMES:?}" "${WORK:?}"
mkdir -p "$WORK/sif" "$WORK/apptainer-cache"
export APPTAINER_CACHEDIR="$WORK/apptainer-cache" APPTAINER_TMPDIR="/tmp/$USER-apptainer-$SLURM_JOB_ID"
mkdir -p "$APPTAINER_TMPDIR"; trap 'rm -rf "$APPTAINER_TMPDIR"' EXIT
df -h /tmp | tail -1
for name in $NAMES; do
  uri=$(awk -v n="$name" '$1 == n {print $2}' images.txt)
  if [ ! -s "$WORK/sif/$name.sif" ]; then
    rm -f "$WORK/sif/$name.sif.part"
    apptainer pull "$WORK/sif/$name.sif.part" "$uri"
    mv "$WORK/sif/$name.sif.part" "$WORK/sif/$name.sif"
  fi
  ls -l "$WORK/sif/$name.sif"
done
